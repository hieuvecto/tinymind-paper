"""CPU-only residual regression over the frozen EXP006A Procrustes map."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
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
pilot = run_path(str(ROOT / "experiments/007a_frozen_latent_prediction.py"))
old = pilot["old"]
unit = pilot["unit"]
check_time = pilot["check_time"]
EPS = pilot["EPS"]
SEEDS = pilot["SEEDS"]
METRICS = pilot["METRICS"]
RATES = pilot["RATES"]
BUDGET = pilot["BUDGET"]
SIZES = (256, 128, 800)
DIM = 64
ALPHA = .25
PENALTY = .01
RESIDUALS = ("residual_mlp", "linear_residual", "shuffled_residual", "mask_trained_residual")
ARCHIVED = ("mlp", "mask_trained_mlp")
HISTORICAL = {
    "006a": "3acdcb04f82d4c791528a825efd5fdd14e546b8cee2c2d74e70e8ab791980546",
    "007a": "fecab2f3b2cba23fe2454599d4b7e399a63fcfc4175bea6390135cbc33e54d0f",
}


class FrozenBase:
    def __init__(self, source, target):
        matrix, self.scale = old["procrustes"](source, target)
        self.matrix = matrix
        self.matrix.setflags(write=False)

    def fingerprint(self):
        return sha256(self.matrix.tobytes()).hexdigest()

    def project(self, context):
        return unit(context @ self.matrix)

    def historical(self, context):
        return (context @ self.matrix) * self.scale


def residual_model(method, seed, size):
    rng = pilot["training_rng"](seed, size, DIM, 0, 0)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(rng.integers(2**32)))
        if method == "linear_residual":
            final = model = nn.Linear(DIM, DIM)
        else:
            first = nn.Linear(DIM, 32)
            final = nn.Linear(32, DIM)
            model = nn.Sequential(first, nn.GELU(approximate="none"), final)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
    return model


def tensor(array):
    return torch.from_numpy(array.astype(np.float32))


def objective(residual, base, target):
    prediction = F.normalize(base + ALPHA * residual, dim=1, eps=EPS)
    mse = F.mse_loss(prediction, target)
    penalty = residual.square().mean()
    return mse + PENALTY * penalty, mse, penalty


def dev_diagnostics(model, context, base, targets):
    with torch.inference_mode():
        result = objective(model(context), base, targets)
        if not all(torch.isfinite(item) for item in result):
            raise ValueError("Non-finite dev diagnostic")
    return dict(zip(("objective", "target_mse", "residual_mse"), (x.item() for x in result), strict=True))


def train(model, method, base, source, target, dev, seed, deadline, curves, dev_rows):
    start = perf_counter()
    size = len(source)
    batch_rng = pilot["training_rng"](seed, size, DIM, 0, 1)
    mask_rng = pilot["training_rng"](seed, size, DIM, 0, 2)
    context = unit(source)
    clean_x = tensor(context)
    clean_b = tensor(base.project(context))
    y = tensor(unit(target))
    if method == "shuffled_residual":
        rng = old["control_rng"](seed, size, DIM, 0, 1)
        y = y[old["derangement"](rng, size)]
    dev_x = unit(dev[0])
    dev_args = (tensor(dev_x), tensor(base.project(dev_x)), tensor(unit(dev[1])))
    labels = {"method": method, "fit_pairs": size, "dimension": DIM, "seed": seed}
    tick = perf_counter()
    dev_rows.append(labels | {"epoch": 0} | dev_diagnostics(model, *dev_args))
    dev_seconds = perf_counter() - tick
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01,
                                  betas=(.9, .999), eps=1e-8, foreach=False, fused=False)
    for epoch in range(1, pilot["EPOCHS"] + 1):
        check_time(deadline)
        tick = perf_counter()
        order = batch_rng.permutation(size)
        totals = np.zeros(3)
        for offset in range(0, size, 64):
            rows = order[offset:offset + 64]
            x, b = clean_x[rows], clean_b[rows]
            if method == "mask_trained_residual":
                keep = mask_rng.random((len(rows), DIM)) >= .25
                masked = pilot["mask_rows"](context[rows], keep)
                x, b = tensor(masked), tensor(base.project(masked))
            loss, mse, penalty = objective(model(x), b, y[rows])
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss for {method} seed {seed} size {size} epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += np.array([loss.item(), mse.item(), penalty.item()]) * len(rows)
        curves.append(labels | {"epoch": epoch, "epoch_seconds": perf_counter() - tick}
                      | dict(zip(("train_objective", "train_target_mse", "train_residual_mse"),
                                 totals / size, strict=True)))
    tick = perf_counter()
    model.eval()
    dev_rows.append(labels | {"epoch": pilot["EPOCHS"]} | dev_diagnostics(model, *dev_args))
    dev_seconds += perf_counter() - tick
    return perf_counter() - start - dev_seconds, dev_seconds


def predict_residual(base, model, context, alpha):
    x = unit(context)
    baseline = base.project(x)
    if not alpha:
        return baseline, None, baseline, 0.
    tick = perf_counter()
    with torch.inference_mode():
        residual = model(tensor(x)).numpy().astype(np.float64)
    output = baseline + alpha * residual
    return output, residual, baseline, perf_counter() - tick


def measure_prediction(prediction, expected, residual, baseline):
    estimate, stats = pilot["prediction_stats"](prediction, expected)
    if residual is not None:
        residual_norm = np.linalg.norm(residual, axis=1)
        base_norm = np.linalg.norm(baseline, axis=1)
        ratio = (residual_norm / np.maximum(base_norm, EPS)).mean()
        stats.update(mean_residual_norm=float(residual_norm.mean()), mean_base_norm=float(base_norm.mean()),
                     mean_residual_to_base=float(ratio), mean_scaled_residual_to_base=float(ALPHA * ratio))
    return estimate, stats


def read_historical(path, expected_hash):
    if old["file_hash"](path) != expected_hash:
        raise ValueError(f"Historical result hash mismatch: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def source_rows():
    hist_006a = read_historical(ROOT / "results/006a_metrics.csv", HISTORICAL["006a"])
    hist_007a = read_historical(ROOT / "results/007a_metrics.csv", HISTORICAL["007a"])
    original = {
        (r["method"], int(r["fit_pairs"]), int(r["seed"])): r for r in hist_006a
        if r["direction"] == "text_to_image" and r["dimension"] == "64"
    }
    previous = {
        (r["method"], int(r["fit_pairs"]), int(r["seed"]), int(r["mask_percent"])): r for r in hist_007a
        if r["direction"] == "text_to_image" and r["dimension"] == "64"
    }
    return original, previous


def exact_historical(row, expected):
    difference = max(abs(row[key] - float(expected[key])) for key in (*METRICS, "median_rank"))
    if difference > 1e-12:
        raise ValueError(f"Historical quality mismatch for {expected['method']}, {expected['seed']}, {expected['fit_pairs']}")
    return difference


def score(predict, queries, gallery, expected, relevance, deadline, reference=None):
    details, endpoints, ranks, references = [], [], [], []
    predict_seconds = scoring_seconds = residual_seconds = 0.
    max_order_difference = 0
    max_score_difference = 0.
    for i, query in enumerate(queries):
        check_time(deadline)
        tick = perf_counter()
        raw, residual, baseline, increment = predict(query)
        residual_seconds += increment
        predict_seconds += perf_counter() - tick
        tick = perf_counter()
        estimate, stats = measure_prediction(raw, expected, residual, baseline)
        scores = estimate @ gallery.T
        order = old["rank_scores"](scores)
        if reference is None:
            references.append((order, scores))
        else:
            ref_order, ref_scores = reference[i]
            max_order_difference = max(max_order_difference, int(np.count_nonzero(order != ref_order)))
            max_score_difference = max(max_score_difference, float(np.max(np.abs(scores - ref_scores))))
        values, first = old["query_metrics"](order, relevance)
        endpoints.append(values)
        ranks.append(first)
        details.append(stats)
        scoring_seconds += perf_counter() - tick
    metrics = np.mean(endpoints, axis=0)
    row = dict(zip(METRICS, map(float, metrics.mean(axis=0)), strict=True))
    row.update({key: float(np.mean([part[key] for part in details])) for key in details[0]})
    row.update(median_rank=float(np.median(np.mean(ranks, axis=0))),
               prediction_seconds=predict_seconds, scoring_seconds=scoring_seconds,
               residual_inference_seconds=residual_seconds)
    if reference is not None:
        row.update(parity_rank_entries_differ=max_order_difference, parity_max_score_difference=max_score_difference)
        if max_order_difference or max_score_difference > 1e-12:
            raise ValueError("Residual-disabled rankings or scores diverge from frozen Procrustes")
    return metrics, row, references


def sample_scores(context, rate):
    return tuple(context if keep is None else pilot["mask_rows"](context, keep)
                 for keep in pilot["heldout_masks"](context.shape, 0, rate))


def archived_row(row):
    integers = ("predictor_parameters", "predictor_bytes", "projection_and_predictor_bytes")
    floats = (*METRICS, "median_rank", "target_cosine", "target_mse", "mean_raw_pred_norm",
              "pred_total_variance", "pred_effective_rank")
    return {key: int(row[key]) for key in integers} | {key: float(row[key]) for key in floats}


def evaluate(cache, deadline):
    start = perf_counter()
    if old["file_hash"](cache / "006a_cache_manifest.json") != pilot["MANIFEST_HASH"]:
        raise ValueError("Expected the exact EXP006A cache manifest")
    index, array, manifest = old["load_cache"](cache)
    cache_seconds = perf_counter() - start
    original, previous = source_rows()
    relevance = old["relevance"](np.array([row["caption_classes"] for row in index[900:]]))
    text, image = array["minilm_text"], array["dinov2_image"]
    rows, curves, dev_rows, costs, parity, skips = [], [], [], [], [], []
    groups = defaultdict(list)
    timed_out = False
    checked_006a = checked_007a = 0
    try:
        for size in SIZES:
            for seed in SEEDS:
                check_time(deadline)
                paired = np.random.default_rng(seed).permutation(800)[:size]
                tick = perf_counter()
                train_text, train_image = text[paired * 5], image[paired]
                tx, im = old["fit_pca"](train_text), old["fit_pca"](train_image)
                fit_seconds = perf_counter() - tick
                ranks = tx[1].shape[1], im[1].shape[1]
                if min(ranks) < DIM:
                    skips.append({"fit_pairs": size, "seed": seed, "text_rank": ranks[0], "image_rank": ranks[1]})
                    continue
                tick = perf_counter()
                source, target = [(data - mean) @ basis[:, :DIM]
                                  for data, (mean, basis) in zip((train_text, train_image), (tx, im), strict=True)]
                raw_query = (text[4500:] - tx[0]) @ tx[1][:, :DIM]
                gallery = unit((image[900:] - im[0]) @ im[1][:, :DIM])
                expected = np.repeat(gallery, 5, axis=0)
                dev = ((text[4000:4500] - tx[0]) @ tx[1][:, :DIM],
                       np.repeat((image[800:900] - im[0]) @ im[1][:, :DIM], 5, axis=0))
                projection_seconds = perf_counter() - tick
                tick = perf_counter()
                base = FrozenBase(source, target)
                base_seconds = perf_counter() - tick
                fingerprint = base.fingerprint()
                tick = perf_counter()
                ridge, _ = old["fit_mapping"]("ridge", source, target, seed, size, DIM, 0, None)
                ridge_seconds = perf_counter() - tick
                pca_bytes = 8 * (len(tx[0]) + len(im[0])) * (1 + DIM)
                base_bytes = base.matrix.nbytes
                costs.append({"fit_pairs": size, "seed": seed, "dimension": DIM,
                              "pca_fit_seconds": fit_seconds, "pca_projection_seconds": projection_seconds,
                              "pca_bytes": pca_bytes, "base_fit_seconds": base_seconds, "base_bytes": base_bytes,
                              "historical_ridge_fit_seconds": ridge_seconds})
                queries = {rate: sample_scores(raw_query, rate) for rate in RATES}
                references = {}

                def add_row(name, rate, fields, metrics=None, archived=False):
                    rows.append({"direction": "text_to_image", "method": name, "fit_pairs": size,
                                 "dimension": DIM, "seed": seed, "mask_percent": rate,
                                 "draws": 3 if rate else 1, "queries": len(relevance), "gallery": len(gallery),
                                 "measurement_source": "exact_EXP007A_archive" if archived else "EXP007B_CPU",
                                 **fields})
                    if metrics is not None and rate == 0:
                        groups[name, size].append((seed, old["group_values"](metrics, "text_to_image")))

                for name in ("procrustes", "ridge"):
                    for rate, inputs in queries.items():
                        def baseline(query):
                            raw = base.historical(query) if name == "procrustes" else query @ ridge
                            return raw, None, None, 0.

                        metrics, row, ranks_and_scores = score(baseline, inputs, gallery, expected, relevance, deadline)
                        if name == "procrustes":
                            references[rate] = ranks_and_scores
                        exact_historical({"method": name, "seed": seed, "fit_pairs": size, **row},
                                         previous[name, size, seed, rate])
                        checked_007a += 6
                        if rate == 0:
                            exact_historical(row, original[name, size, seed])
                            checked_006a += 6
                        bytes_ = base_bytes + 8 if name == "procrustes" else ridge.nbytes
                        add_row(name, rate, row | {"predictor_bytes": bytes_,
                                                  "projection_and_predictor_bytes": pca_bytes + bytes_}, metrics)

                for name in RESIDUALS:
                    check_time(deadline)
                    model = residual_model(name, seed, size)
                    with torch.inference_mode():
                        initialized = model(tensor(unit(raw_query)))
                    if torch.count_nonzero(initialized).item():
                        raise ValueError("Expected the initialized residual to be identically zero")
                    params, rest_bytes = pilot["parameter_count"](model)
                    if name == "residual_mlp":
                        # Validate the initialized alpha=.25 formula before training.
                        _, initial, _ = score(lambda q: predict_residual(base, model, q, ALPHA),
                                              queries[0], gallery, expected, relevance, deadline, references[0])
                    fit, dev_time = train(model, name, base, source, target, dev, seed, deadline, curves, dev_rows)
                    if base.matrix.flags.writeable or base.fingerprint() != fingerprint:
                        raise ValueError("The fitted Procrustes matrix was modified during training")
                    for rate, inputs in queries.items():
                        metrics, row, _ = score(lambda q: predict_residual(base, model, q, ALPHA),
                                                 inputs, gallery, expected, relevance, deadline)
                        add_row(name, rate, row | {
                            "residual_alpha": ALPHA, "incremental_fit_seconds_shared": fit,
                            "dev_diagnostics_seconds_shared": dev_time, "predictor_bytes": base_bytes + rest_bytes,
                            "projection_and_predictor_bytes": pca_bytes + base_bytes + rest_bytes,
                            "residual_parameters": params, "residual_bytes": rest_bytes,
                        }, metrics)
                        if name != "residual_mlp":
                            continue
                        metrics, disabled, _ = score(lambda q: predict_residual(base, model, q, 0),
                                                      inputs, gallery, expected, relevance, deadline, references[rate])
                        delta = exact_historical(disabled, previous["procrustes", size, seed, rate])
                        if rate == 0:
                            delta = max(delta, exact_historical(disabled, original["procrustes", size, seed]))
                        add_row("residual_disabled", rate, disabled | {
                            "residual_alpha": 0., "predictor_bytes": base_bytes,
                            "projection_and_predictor_bytes": pca_bytes + base_bytes,
                        }, metrics)
                        parity.append({"fit_pairs": size, "seed": seed, "mask_percent": rate,
                                       "ranking_entries_differ": disabled["parity_rank_entries_differ"],
                                       "max_score_difference": disabled["parity_max_score_difference"],
                                       "max_historical_metric_difference": delta,
                                       "initialized_clean_max_score_difference":
                                           initial["parity_max_score_difference"] if rate == 0 else None,
                                       "base_matrix_sha256_before": fingerprint,
                                       "base_matrix_sha256_after": base.fingerprint()})
                for name in ARCHIVED:
                    for rate in RATES:
                        add_row(name, rate, archived_row(previous[name, size, seed, rate]), archived=True)
                print(f"Finished {size}/{DIM}, seed {seed}; frozen base and alpha=0 parity verified", flush=True)
    except pilot["BudgetExceeded"] as error:
        print(str(error), flush=True)
        timed_out = True
    metadata = {"cache_read_and_validation_seconds": cache_seconds,
                "historical_encoder_wall_seconds": manifest["encoder_wall_seconds"],
                "historical_encoder_peak_rss_kib": manifest["encoder_peak_rss_kib"],
                "cache_array_bytes": manifest["array_storage_bytes"], "deadline_reached": timed_out,
                "checked_EXP006A_closed_form_fields": checked_006a, "checked_EXP007A_closed_form_fields": checked_007a}
    return rows, curves, dev_rows, costs, parity, skips, groups, metadata


def primary_screen(groups):
    controls = ("procrustes", "linear_residual", "shuffled_residual")
    arms = {name: dict(groups.get((name, 256), [])) for name in ("residual_mlp", *controls)}
    if any(set(group) != set(SEEDS) for group in arms.values()):
        return {"status": "unevaluated"}
    bootstrap = old["bootstrap_weights"](200)
    fitted = arms["residual_mlp"]
    mean = np.mean([fitted[s] for s in SEEDS], axis=0)
    effects, deltas, baselines = [], {}, {}
    for name in controls:
        differences = {s: fitted[s] - arms[name][s] for s in SEEDS}
        combined = np.mean(list(differences.values()), axis=0)
        deltas[name] = float(combined[:, 0].mean())
        baselines[name] = float(np.mean([arm[:, 0].mean() for arm in arms[name].values()]))
        for seed, image_values in [*differences.items(), ("mean", combined)]:
            effects.append({"control": name, "seed": seed,
                            **{f"difference_{key}": float(value) for key, value in
                               zip(METRICS, image_values.mean(axis=0), strict=True)},
                            **old["intervals"](image_values, bootstrap)})
    criteria = {
        "at_least_2pp_vs_procrustes": deltas["procrustes"] >= .02,
        "positive_vs_procrustes_each_seed": all(
            (fitted[s] - arms["procrustes"][s])[:, 0].mean() > 0 for s in SEEDS),
        "positive_mean_vs_linear_residual": deltas["linear_residual"] > 0.,
        "positive_mean_vs_shuffled_residual": deltas["shuffled_residual"] > 0.,
    }
    criteria = {key: bool(value) for key, value in criteria.items()}
    return {"status": "passed" if all(criteria.values()) else "failed", "criteria": criteria,
            "residual_mlp_mean_recall_at_1": float(mean[:, 0].mean()), "control_mean_recall_at_1": baselines,
            "intervals": old["intervals"](mean, bootstrap), "paired_effects": effects}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["fit_pairs"], row["mask_percent"]].append(row)
    summary = []
    for (name, size, rate), members in groups.items():
        fields = (*METRICS, "median_rank", "target_cosine", "target_mse", "mean_raw_pred_norm",
                  "pred_total_variance", "pred_effective_rank", "mean_residual_norm", "mean_base_norm",
                  "mean_residual_to_base", "mean_scaled_residual_to_base")
        summary.append({"method": name, "fit_pairs": size, "dimension": DIM, "mask_percent": rate,
                        "seed_count": len(members), "measurement_source": members[0]["measurement_source"],
                        **{key: float(np.mean([row[key] for row in members])) for key in fields if key in members[0]},
                        **{f"{key}_seed_sd": float(np.std([row[key] for row in members], ddof=1))
                           for key in METRICS if len(members) > 1}})
    clean = {row["method"]: row["recall_at_1"] for row in summary
             if row["fit_pairs"] == 256 and row["mask_percent"] == 0 and row["seed_count"] == len(SEEDS)}
    robustness = []
    for row in summary:
        name = row["method"]
        if row["fit_pairs"] != 256 or name not in clean or row["seed_count"] != len(SEEDS):
            continue
        drop = clean[name] - row["recall_at_1"]
        robustness.append({"method": name, "fit_pairs": 256, "dimension": DIM, "mask_percent": row["mask_percent"],
                           "clean_recall_at_1": clean[name], "masked_recall_at_1": row["recall_at_1"],
                           "absolute_drop": drop, "relative_drop": drop / clean[name] if clean[name] else None})
    return summary, robustness


def plots(output, summary, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"procrustes": "Frozen Procrustes", "ridge": "Ridge", "residual_mlp": "Residual MLP",
              "linear_residual": "Linear residual", "shuffled_residual": "Shuffled residual",
              "mask_trained_residual": "Mask-trained residual", "mlp": "EXP007A clean MLP",
              "mask_trained_mlp": "EXP007A mask-trained MLP"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for method, label in labels.items():
        available = [r for r in summary if r["method"] == method and r["seed_count"] == len(SEEDS)]
        clean = sorted((r["fit_pairs"], 100 * r["recall_at_1"]) for r in available if r["mask_percent"] == 0)
        masked = sorted((r["mask_percent"], 100 * r["recall_at_1"]) for r in available if r["fit_pairs"] == 256)
        style = "--" if method in ARCHIVED else "-"
        for axis, points in zip(axes, (clean, masked), strict=True):
            if points:
                axis.plot(*zip(*points), marker="o", linestyle=style, label=label)
    axes[0].set(xscale="log", xlabel="Fit pairs (64 PCA dimensions)", title="Clean inputs")
    axes[0].set_xticks(sorted(SIZES), labels=sorted(SIZES))
    axes[0].minorticks_off()
    axes[1].set(xlabel="Masked coordinates (%)", title="Corruption at 256 pairs", xticks=RATES)
    for axis in axes:
        axis.set_ylabel("Text-to-image Recall@1 (%)")
        axis.grid(alpha=.2)
    if axes[0].has_data():
        axes[0].legend(fontsize="small", ncols=2)
    fig.savefig(output / "007b_retrieval.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for method in RESIDUALS:
        points = defaultdict(list)
        for row in curves:
            if row["method"] == method and row["fit_pairs"] == 256:
                points[row["epoch"]].append(row["train_objective"])
        if points:
            x = sorted(points)
            axis.plot(x, [np.mean(points[i]) for i in x], label=labels[method])
    axis.set(xlabel="Epoch", ylabel="Normalized target MSE + residual penalty",
             title="Residual training objective at 256 pairs")
    axis.grid(alpha=.2)
    if axis.has_data():
        axis.legend()
    fig.savefig(output / "007b_training.png", dpi=150)
    plt.close(fig)


def main(cache, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    with threadpool_limits(limits=2):
        rows, curves, dev, costs, parity, skips, groups, metadata = evaluate(cache, start + BUDGET)
        elapsed = perf_counter() - start
        summary, robustness = summarize(rows)
        screen = primary_screen(groups)
    for name, records in (("metrics", rows), ("curves", curves), ("dev", dev), ("fit_cost", costs),
                          ("parity", parity), ("aggregate", summary), ("robustness", robustness)):
        pilot["write_csv"](output / f"007b_{name}.csv", records)
    pilot["write_csv"](output / "007b_skipped.csv", skips, ("fit_pairs", "seed", "text_rank", "image_rank"))
    old["write_json"](output / "007b_screen.json", screen)
    plots(output, summary, curves)
    old["write_json"](output / "007b_cost.json", metadata | {
        "training_evaluation_wall_seconds": elapsed, "full_wall_seconds": perf_counter() - start,
        "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss, "budget_seconds": BUDGET,
        "metric_rows": len(rows), "epoch_rows": len(curves), "dev_rows": len(dev), "parity_rows": len(parity),
        "rank_skips": len(skips), "threads": 2,
    })
    print(f"{len(rows)} metric rows, {len(curves)} epoch rows, {len(parity)} parity rows, "
          f"{len(skips)} rank skips, primary {screen['status']}, evaluation wall {elapsed:.2f}s")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache/006a")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.cache, args.output)
