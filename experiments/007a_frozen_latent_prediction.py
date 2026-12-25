"""CPU latent prediction and corruption robustness using only the EXP006A numerical cache."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
old = run_path(str(ROOT / "experiments/006a_flickr8k_alignment.py"))
MANIFEST_HASH = "8d2f9616f07ae2c1b31f9d24f9de7c1edbc994342272d67d8c67cdc258e3f927"
GRID = {16: 8, 64: 32, 128: 64, 256: 64, 800: 64}
SEEDS = old["SEEDS"]
DIRECTIONS = old["DIRECTIONS"]
METRICS = old["METRICS"]
RATES = (0, 25, 50)
LEARNED = ("mlp", "linear", "shuffled_mlp", "mask_trained_mlp")
BASES = ("procrustes", "ridge", "constant", "chance")
EPS = 1e-12
EPOCHS = 100
BUDGET = 1200


class BudgetExceeded(RuntimeError):
    pass


def check_time(deadline):
    if perf_counter() >= deadline:
        raise BudgetExceeded("1,200-second training and evaluation deadline reached")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), EPS)


def mask_rows(x, keep):
    return unit(np.where(keep, x, 0))


def training_rng(seed, pairs, dim, direction, stream):
    return np.random.default_rng(np.random.SeedSequence([70711, seed, pairs, dim, direction, stream]))


def heldout_masks(shape, direction, rate):
    if rate == 0:
        return (None,)
    return tuple(
        np.random.default_rng(np.random.SeedSequence([70721, shape[1], direction, rate, draw]))
        .random(shape) >= rate / 100
        for draw in range(3)
    )


def predictor(name, dim, init_seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(init_seed)
        if name == "linear":
            return nn.Linear(dim, dim)
        return nn.Sequential(nn.Linear(dim, 128), nn.GELU(approximate="none"), nn.Linear(128, dim))


def train(name, inputs, targets, seed, direction, deadline, curves):
    pairs, dim = inputs.shape
    init_seed = int(training_rng(seed, pairs, dim, direction, 0).integers(2**32))
    start = perf_counter()
    model = predictor(name, dim, init_seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01, betas=(.9, .999),
                                  eps=1e-8, foreach=False, fused=False)
    x = torch.from_numpy(unit(inputs).astype(np.float32))
    y = torch.from_numpy(unit(targets).astype(np.float32))
    if name == "shuffled_mlp":
        rng = old["control_rng"](seed, pairs, dim, direction, 1)
        y = y[old["derangement"](rng, pairs)]
    batches = training_rng(seed, pairs, dim, direction, 1)
    masks = training_rng(seed, pairs, dim, direction, 2)
    for epoch in range(1, EPOCHS + 1):
        check_time(deadline)
        epoch_start = perf_counter()
        order = batches.permutation(pairs)
        total = 0.
        for offset in range(0, pairs, 64):
            rows = order[offset:offset + 64]
            batch = x[rows]
            if name == "mask_trained_mlp":
                keep = torch.from_numpy(masks.random(batch.shape) >= .25)
                batch = F.normalize(batch * keep, dim=1, eps=EPS)
            estimate = F.normalize(model(batch), dim=1, eps=EPS)
            loss = F.mse_loss(estimate, y[rows])
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss for {name}, seed {seed}, size {pairs}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        curves.append({
            "direction": DIRECTIONS[direction], "method": name, "seed": seed, "fit_pairs": pairs,
            "dimension": dim, "epoch": epoch, "train_loss": total / pairs,
            "epoch_seconds": perf_counter() - epoch_start,
        })
    return model.eval(), perf_counter() - start


def parameter_count(model):
    params = tuple(model.parameters())
    return sum(p.numel() for p in params), sum(p.numel() * p.element_size() for p in params)


def prediction_stats(raw, expected):
    predicted = unit(raw)
    cosine = np.einsum("ij,ij->i", predicted, expected)
    component_mse = np.square(predicted - expected).mean(axis=1)
    centered = predicted - predicted.mean(axis=0)
    covariance = centered.T @ centered / len(centered)
    variances = np.clip(np.linalg.eigvalsh(covariance), 0, None)
    total = float(variances.sum())
    effective_rank = 0.
    if total > EPS:
        positive = variances[variances > 0] / total
        effective_rank = float(np.exp(-np.sum(positive * np.log(positive))))
    return predicted, {
        "target_cosine": float(cosine.mean()), "target_mse": float(component_mse.mean()),
        "mean_raw_pred_norm": float(np.linalg.norm(raw, axis=1).mean()),
        "pred_total_variance": total, "pred_effective_rank": effective_rank,
    }


def score_arm(name, context, gallery, expected, positives, masks, predict, deadline, chance_order):
    values, ranks, diagnostics = [], [], []
    inference_seconds = scoring_seconds = 0.
    for keep in masks:
        check_time(deadline)
        started = perf_counter()
        if name == "chance":
            order = chance_order
        else:
            query = mask_rows(context, keep) if keep is not None else context
            raw = predict(query)
            inference_seconds += perf_counter() - started
            started = perf_counter()
            estimate, stats = prediction_stats(raw, expected)
            diagnostics.append(stats)
            order = old["rank_scores"](estimate @ gallery.T)
        result, first = old["query_metrics"](order, positives)
        values.append(result)
        ranks.append(first)
        scoring_seconds += perf_counter() - started
    metrics = np.mean(values, axis=0)
    stats = {key: float(np.mean([item[key] for item in diagnostics]))
             for key in diagnostics[0]} if diagnostics else {}
    return metrics, {
        "median_rank": float(np.median(np.mean(ranks, axis=0))),
        **stats, "predict_seconds": inference_seconds, "score_seconds": scoring_seconds,
    }


def record(rows, evidence, direction, name, size, dim, seed, rate, positives, values, **details):
    row = {
        "direction": direction, "method": name, "fit_pairs": size, "dimension": dim,
        "seed": seed, "mask_percent": rate, "queries": len(positives), "gallery": positives.shape[1],
        "draws": 3 if rate else 1, **dict(zip(METRICS, values.mean(axis=0), strict=True)), **details,
    }
    rows.append(row)
    evidence[direction, name, size, dim, rate].append((row, old["group_values"](values, direction)))


def chance_order(positives, direction):
    rng = np.random.default_rng(np.random.SeedSequence([60621, direction, 2]))
    return np.array([rng.permutation(positives.shape[1]) for _ in positives])


def verify_historical(row, historic):
    key = tuple(row[k] for k in ("direction", "method", "fit_pairs", "dimension", "seed"))
    reference = historic[key]
    checked = (*METRICS, "median_rank")
    for metric in checked:
        if abs(row[metric] - float(reference[metric])) > 1e-12:
            raise ValueError(f"EXP006A replay diverged for {key} in {metric}")
    return len(checked)


def evaluate(cache, historical_path, deadline):
    start = perf_counter()
    if old["file_hash"](cache / "006a_cache_manifest.json") != MANIFEST_HASH:
        raise ValueError("Expected the exact verified EXP006A cache manifest")
    index, vectors, manifest = old["load_cache"](cache)
    cache_seconds = perf_counter() - start
    with historical_path.open(newline="", encoding="utf-8") as stream:
        historic = {tuple(row[key] if key in ("direction", "method") else int(row[key])
                          for key in ("direction", "method", "fit_pairs", "dimension", "seed")): row
                    for row in csv.DictReader(stream)}
    relevance = old["relevance"](np.array([row["caption_classes"] for row in index[900:]]))
    positives = (relevance, relevance.T)
    text, image = vectors["minilm_text"], vectors["dinov2_image"]
    tests = (text[4500:], image[900:])
    clip = (vectors["clip_text"][4500:], vectors["clip_image"][900:])
    rows, curves, skips, pca_costs = [], [], [], []
    evidence = defaultdict(list)
    verified_fields = 0
    timed_out = False
    projections = {}
    try:
        for direction in range(2):
            check_time(deadline)
            names = DIRECTIONS[direction]
            random_order = chance_order(positives[direction], direction)
            start = perf_counter()
            scores = unit(clip[direction]) @ unit(clip[1 - direction]).T
            values, first = old["query_metrics"](old["rank_scores"](scores), positives[direction])
            record(rows, evidence, names, "clip_native", 0, 512, 0, 0, positives[direction], values,
                   median_rank=float(np.median(first)), score_seconds=perf_counter() - start)
            verified_fields += verify_historical(rows[-1], historic)
            for size, seed in product((256, 16, 64, 128, 800), SEEDS):
                check_time(deadline)
                dim = GRID[size]
                if (size, seed) not in projections:
                    paired = np.random.default_rng(seed).permutation(800)[:size]
                    train_paired = (text[5 * paired], image[paired])
                    start = perf_counter()
                    pcas = tuple(old["fit_pca"](arm) for arm in train_paired)
                    fit_seconds = perf_counter() - start
                    ranks = tuple(pca[1].shape[1] for pca in pcas)
                    if min(ranks) < dim:
                        projections[size, seed] = (None, None, ranks)
                    else:
                        start = perf_counter()
                        coords = tuple((arm - mean) @ basis[:, :dim]
                                       for arm, (mean, basis) in zip(train_paired, pcas, strict=True))
                        heldout = tuple((arm - mean) @ basis[:, :dim]
                                        for arm, (mean, basis) in zip(tests, pcas, strict=True))
                        projections[size, seed] = (coords, heldout, ranks)
                        count = sum(mean.size + basis[:, :dim].size for mean, basis in pcas)
                        pca_costs.append({"seed": seed, "fit_pairs": size, "dimension": dim,
                                          "pca_parameters": count, "pca_bytes": 8 * count,
                                          "pca_fit_seconds": fit_seconds,
                                          "pca_project_seconds": perf_counter() - start})
                coords, heldout, ranks = projections[size, seed]
                if coords is None:
                    skips.append({"direction": names, "seed": seed, "fit_pairs": size, "dimension": dim,
                                  "text_rank": ranks[0], "image_rank": ranks[1], "reason": "centered_rank"})
                    continue
                source, target = coords[direction], coords[1 - direction]
                context, raw_gallery = heldout[direction], heldout[1 - direction]
                gallery = unit(raw_gallery)
                expected = np.repeat(gallery, 5, axis=0) if direction == 0 else gallery[::5]
                masks = {rate: heldout_masks(context.shape, direction, rate) for rate in RATES}
                for name in (*LEARNED, *BASES):
                    check_time(deadline)
                    training_seconds = 0.
                    if name in LEARNED:
                        model, training_seconds = train(name, source, target, seed, direction, deadline, curves)
                        count, size_bytes = parameter_count(model)

                        def predict(query):
                            with torch.inference_mode():
                                return model(torch.from_numpy(unit(query).astype(np.float32))).numpy().astype(float)

                    elif name in ("procrustes", "ridge"):
                        start = perf_counter()
                        mapping, scale = old["fit_mapping"](name, source, target, seed, size, dim, direction, None)
                        training_seconds = perf_counter() - start
                        count = mapping.size + int(name == "procrustes")
                        size_bytes = 8 * count

                        def predict(query):
                            return (query @ mapping) * scale

                    elif name == "constant":
                        start = perf_counter()
                        center = unit(target).mean(axis=0)
                        count, size_bytes = dim, 8 * dim
                        training_seconds = perf_counter() - start

                        def predict(query):
                            return np.broadcast_to(center, query.shape)

                    else:
                        count = size_bytes = 0
                        predict = None

                    for rate in RATES:
                        values, details = score_arm(name, context, gallery, expected, positives[direction],
                                                    masks[rate], predict, deadline, random_order)
                        record(rows, evidence, names, name, size, dim, seed, rate, positives[direction], values,
                               **details, fit_seconds_shared_over_masks=training_seconds,
                               predictor_parameters=count, predictor_bytes=size_bytes,
                               projection_and_predictor_bytes=8 * (768 * (dim + 1)) + size_bytes
                               if name != "chance" else 0)
                        if rate == 0 and name in ("procrustes", "ridge"):
                            verified_fields += verify_historical(rows[-1], historic)
                print(f"Finished {names} {size}/{dim}, seed {seed}", flush=True)
    except BudgetExceeded as error:
        print(str(error), flush=True)
        timed_out = True
    metadata = {
        "cache_read_and_validation_seconds": cache_seconds, "cache_array_storage_bytes": manifest["array_storage_bytes"],
        "cache_total_bytes": sum(p.stat().st_size for p in cache.iterdir() if p.is_file()),
        "historical_encoder_wall_seconds": manifest["encoder_wall_seconds"],
        "historical_encoder_peak_rss_kib": manifest["encoder_peak_rss_kib"],
        "historical_clean_quality_fields_verified": verified_fields, "deadline_reached": timed_out,
    }
    return rows, curves, skips, pca_costs, evidence, metadata


def aggregate(evidence):
    out = []
    for (direction, name, size, dim, rate), members in evidence.items():
        rows = [row for row, _ in members]
        values = [key for key in (*METRICS, "median_rank", "target_cosine", "target_mse", "mean_raw_pred_norm",
                                  "pred_total_variance", "pred_effective_rank") if key in rows[0]]
        out.append({
            "direction": direction, "method": name, "fit_pairs": size, "dimension": dim, "mask_percent": rate,
            "seed_count": len(rows) if size else 0,
            **{key: float(np.mean([row[key] for row in rows])) for key in values},
            **{f"{metric}_seed_sd": float(np.std([row[metric] for row in rows], ddof=1))
               for metric in METRICS if len(rows) > 1},
        })
    return out


def primary_screen(evidence):
    controls = ("procrustes", "ridge", "linear", "shuffled_mlp")
    arms = {}
    for name in ("mlp", *controls):
        members = evidence.get(("text_to_image", name, 256, 64, 0), [])
        arms[name] = {row["seed"]: values for row, values in members}
    if any(set(group) != set(SEEDS) for group in arms.values()):
        return {"status": "unevaluated"}
    weights = old["bootstrap_weights"](200)
    mlp = arms["mlp"]
    mlp_average = np.mean(list(mlp.values()), axis=0)
    means, comparisons = {}, []
    for name in controls:
        diffs = {seed: mlp[seed] - arms[name][seed] for seed in SEEDS}
        averaged = np.mean(list(diffs.values()), axis=0)
        means[name] = float(averaged.mean(0)[0])
        for seed, group in [*diffs.items(), ("mean", averaged)]:
            comparisons.append({
                "control": name, "seed": seed,
                **{f"difference_{metric}": float(value) for metric, value in zip(METRICS, group.mean(0), strict=True)},
                **old["intervals"](group, weights),
            })
    criteria = {
        "at_least_2pp_vs_procrustes": means["procrustes"] >= .02,
        "at_least_2pp_vs_ridge": means["ridge"] >= .02,
        "positive_mean_vs_linear": means["linear"] > 0,
        "positive_mean_vs_shuffled_mlp": means["shuffled_mlp"] > 0,
        "positive_vs_procrustes_each_seed": all((mlp[s] - arms["procrustes"][s]).mean(0)[0] > 0 for s in SEEDS),
    }
    return {"status": "passed" if all(criteria.values()) else "failed", "criteria": criteria,
            "mlp_mean_recall_at_1": float(mlp_average.mean(0)[0]), "mlp_intervals": old["intervals"](mlp_average, weights),
            "paired_effects": comparisons}


def secondary(summary):
    clean = {(r["direction"], r["method"], r["fit_pairs"]): r for r in summary
             if r["mask_percent"] == 0 and r["seed_count"] == len(SEEDS)}
    efficiency, robustness = [], []
    for direction, name in product(DIRECTIONS, (*LEARNED, *BASES)):
        points = [clean[direction, name, size] for size in GRID if (direction, name, size) in clean]
        row = next((point for point in points if point["recall_at_1"] >= .20), {})
        efficiency.append({"direction": direction, "method": name, "tested_sizes": len(points),
                           "min_pairs_for_20pct_r1": row.get("fit_pairs"), "dimension": row.get("dimension"),
                           "recall_at_1": row.get("recall_at_1")})
    for row in summary:
        key = (row["direction"], row["method"], 256)
        if row["fit_pairs"] != 256 or key not in clean or row["seed_count"] != len(SEEDS):
            continue
        value = clean[key]["recall_at_1"]
        drop = value - row["recall_at_1"]
        robustness.append({"direction": key[0], "method": key[1], "fit_pairs": 256, "dimension": 64,
                           "mask_percent": row["mask_percent"], "clean_recall_at_1": value,
                           "masked_recall_at_1": row["recall_at_1"], "absolute_drop": drop,
                           "relative_drop": drop / value if value else None})
    return efficiency, robustness


def write_csv(path, rows, empty_fields=()):
    if rows:
        old["write_csv"](path, rows)
    else:
        with path.open("x", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(empty_fields)


def plots(output, summary, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"mlp": "Clean MLP", "mask_trained_mlp": "Mask-trained MLP", "linear": "Trainable linear",
              "procrustes": "Procrustes", "ridge": "Ridge", "shuffled_mlp": "Shuffled MLP"}
    fig, panels = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for i, direction in enumerate(DIRECTIONS):
        for name, label in labels.items():
            records = [r for r in summary if r["direction"] == direction and r["method"] == name
                       and r["seed_count"] == len(SEEDS)]
            clean = sorted((r["fit_pairs"], 100 * r["recall_at_1"]) for r in records if not r["mask_percent"])
            masks = sorted((r["mask_percent"], 100 * r["recall_at_1"]) for r in records if r["fit_pairs"] == 256)
            for axis, points in zip(panels[i], (clean, masks), strict=True):
                if points:
                    axis.plot(*zip(*points), marker="o", label=label)
                axis.set_ylabel("Recall@1 (%)")
                axis.grid(alpha=.2)
        panels[i, 0].set(xscale="log", xlabel="Fit pairs (PCA d = 8, 32, 64, 64, 64)",
                         title=direction.replace("_", " ").capitalize() + " · Clean")
        panels[i, 0].set_xticks(list(GRID), labels=list(GRID))
        panels[i, 0].minorticks_off()
        panels[i, 1].set(xlabel="Masked coordinates (%)", title="Corruption at 256 pairs, 64d", xticks=RATES)
    if panels[0, 0].has_data():
        panels[0, 0].legend(fontsize="small", ncol=2)
    fig.savefig(output / "007a_retrieval.png", dpi=150)
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, direction in zip(panels, DIRECTIONS, strict=True):
        for name in LEARNED:
            by_epoch = defaultdict(list)
            for row in curves:
                if row["direction"] == direction and row["method"] == name and row["fit_pairs"] == 256:
                    by_epoch[row["epoch"]].append(row["train_loss"])
            if by_epoch:
                x = sorted(by_epoch)
                axis.plot(x, [np.mean(by_epoch[epoch]) for epoch in x], label=labels[name])
        axis.set(xlabel="Epoch", ylabel="Training MSE", title=direction.replace("_", " ").capitalize())
        axis.grid(alpha=.2)
    if panels[0].has_data():
        panels[0].legend(fontsize="small")
    fig.savefig(output / "007a_training.png", dpi=150)
    plt.close(fig)


def main(cache, historical, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    with threadpool_limits(limits=2):
        rows, curves, skips, pca_costs, outcomes, cost = evaluate(cache, historical, start + BUDGET)
        training_eval = perf_counter() - start
        summary = aggregate(outcomes)
        screen = primary_screen(outcomes)
        efficiency, robustness = secondary(summary)
    for name, records in (("metrics", rows), ("curves", curves), ("aggregate", summary),
                          ("pca_cost", pca_costs), ("sample_efficiency", efficiency), ("robustness", robustness)):
        write_csv(output / f"007a_{name}.csv", records)
    write_csv(output / "007a_skipped.csv", skips,
              ("direction", "seed", "fit_pairs", "dimension", "text_rank", "image_rank", "reason"))
    old["write_json"](output / "007a_screen.json", screen)
    plots(output, summary, curves)
    old["write_json"](output / "007a_cost.json", {
        **cost, "training_evaluation_wall_seconds": training_eval, "full_wall_seconds": perf_counter() - start,
        "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss, "budget_seconds": BUDGET,
        "metric_rows": len(rows), "curve_rows": len(curves), "rank_skips": len(skips), "threads": 2,
    })
    print(f"{len(rows)} metric rows, {len(curves)} epoch rows, {len(skips)} rank skips, "
          f"primary {screen['status']}, training/evaluation wall {training_eval:.2f}s", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache/006a")
    parser.add_argument("--historical", type=Path, default=ROOT / "results/006a_metrics.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.cache, args.historical, args.output)
