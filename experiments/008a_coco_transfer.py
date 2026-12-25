"""Replay Flickr8k source maps, then evaluate frozen and few-shot COCO transfer."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from math import comb
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
residual = run_path(str(ROOT / "experiments/007b_frozen_procrustes_residual.py"))
pilot, old = residual["pilot"], residual["old"]
unit = pilot["unit"]
SEEDS = old["SEEDS"]
TARGET_SEEDS = (80811, 80812, 80813)
SIZES = (16, 64, 256)
METRICS = old["METRICS"]
D = 64
LAMBDA = .1
SOURCE_METHODS = ("procrustes", "ridge", "mlp", "mask_trained_mlp", "residual_mlp",
                  "shuffled", "random_orthogonal")
ADAPT_METHODS = ("prior_0p1", "target_unit", "target_unnormalized", "target_pca")
ARRAY_SHAPES = {"dinov2_image": (456, 384), "minilm_text": (2280, 384),
                "clip_image": (456, 512), "clip_text": (2280, 512)}


def load_target(cache):
    index_file = cache / "008a_index.json"
    manifest = old["read_json"](cache / "008a_cache_manifest.json")
    dataset = old["read_json"](ROOT / "manifests/008a_dataset.json")
    sha = old["file_hash"](index_file)
    if (sha != manifest["index_sha256"] or sha != dataset["index_sha256"]
            or manifest["dataset_manifest_sha256"] != old["file_hash"](ROOT / "manifests/008a_dataset.json")
            or manifest["historical_model_manifest_sha256"] !=
            old["file_hash"](ROOT / "manifests/006a_model_manifest.json")):
        raise ValueError("COCO data or model provenance hash mismatch")
    records = old["read_json"](index_file)
    if [row["split"] for row in records] != ["train"] * 256 + ["val"] * 200:
        raise ValueError("Unexpected COCO split counts or order")
    for field in ("coco_image_id", "flickr_photo_id", "decoded_rgb_sha256"):
        if len({row[field] for row in records}) != 456:
            raise ValueError(f"Duplicate COCO {field}")
    for rows in (records[:256], records[256:]):
        ids = [r["coco_image_id"] for r in rows]
        if ids != sorted(ids):
            raise ValueError("COCO rows are out of official ID order")
    classes, caption_ids = {}, set()
    for row in records:
        ids, labels = row["caption_ids"], row["caption_classes"]
        if (len(ids) != 5 or len(labels) != 5 or ids != sorted(ids) or len(set(ids)) != 5
                or caption_ids.intersection(ids) or str(row["license_id"]) not in dataset["photo_license_catalog"]):
            raise ValueError("Invalid COCO caption or photo-license metadata")
        caption_ids.update(ids)
        if any(classes.setdefault(k, row["split"]) != row["split"] for k in labels):
            raise ValueError("COCO caption relevance class leaks across splits")
    arrays = {}
    for key, shape in ARRAY_SHAPES.items():
        record = manifest["arrays"][key]
        name = cache / f"{key}.npy"
        if (old["file_hash"](name) != record["sha256"] or record["index_sha256"] != sha
                or record["path"] != name.name or name.stat().st_size != record["bytes"]
                or record["dtype"] != "float32" or list(shape) != record["shape"]):
            raise ValueError(f"Cache hash or order mismatch: {name}")
        value = np.load(name, allow_pickle=False)
        if (value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all()
                or np.any(np.linalg.norm(value, axis=1) == 0)):
            raise ValueError(f"Unexpected values, dimensions or dtype: {name}")
        arrays[key] = value.astype(np.float64)
    return records, arrays, manifest


def prior_map(source, target, prior, strength):
    if source.shape != target.shape or not len(source) or strength < 0:
        raise ValueError("Expected matched nonempty score arrays and a nonnegative regularizer")
    covariance = unit(source).T @ unit(target) / len(source)
    u, _, vt = np.linalg.svd(covariance + strength * prior, full_matrices=False)
    return u @ vt


def project(preprocessing, matrix, dimension=D):
    mean, basis = preprocessing
    return (matrix - mean) @ basis[:, :dimension]


def retrieval(prediction, gallery, relevance):
    ranking = old["rank_scores"](unit(prediction) @ unit(gallery).T)
    metrics, first = old["query_metrics"](ranking, relevance)
    means = dict(zip(METRICS, map(float, metrics.mean(axis=0)), strict=True))
    return means | {"median_rank": float(np.median(first))}, old["group_values"](metrics, "text_to_image")


def analytic_chance(relevance):
    """Uniform random-ranking expectations, conditional on each query's positive count."""
    gallery = relevance.shape[1]
    counts, weights = np.unique(relevance.sum(axis=1), return_counts=True)
    positions = np.arange(1, gallery + 1)
    distribution = np.zeros(gallery)
    average_precision = 0.
    for count, weight in zip(counts, weights / len(relevance), strict=True):
        p = int(count)
        distribution += weight * np.array([comb(gallery - rank, p - 1) / comb(gallery, p)
                                           for rank in range(1, gallery + 1)])
        average_precision += weight * float(np.mean((1 + (positions - 1) * (p - 1) / (gallery - 1)) / positions))
    cdf = distribution.cumsum()
    return {f"recall_at_{k}": float(cdf[min(k, gallery) - 1]) for k in (1, 5, 10)} | {
        "mrr": float(distribution @ (1 / positions)), "map": float(average_precision),
        "median_rank": int(np.searchsorted(cdf, .5 - 1e-15)) + 1,
    }


def archive_table(exp, hashes):
    path = ROOT / f"results/{exp}_metrics.csv"
    if old["file_hash"](path) != hashes[exp]:
        raise ValueError(f"Historical {exp} CSV hash mismatch")
    with path.open(newline="") as stream:
        return {(int(row["seed"]), row["method"]): row for row in csv.DictReader(stream)
                if row["direction"] == "text_to_image" and row["fit_pairs"] == "256"
                and row["dimension"] == "64" and row.get("mask_percent", "0") == "0"}


def identity_hash(arrays):
    result = sha256()
    for array in arrays:
        result.update(array.tobytes())
    return result.hexdigest()


def source_outputs(models, context):
    base, maps, nets = models
    for name, (matrix, scale) in maps.items():
        yield name, lambda matrix=matrix, scale=scale: (context @ matrix) * scale
    for name, net in nets.items():
        def infer(net=net, name=name):
            if name == "residual_mlp":
                return residual["predict_residual"](base, net, context, residual["ALPHA"])[0]
            with torch.inference_mode():
                return net(torch.from_numpy(unit(context).astype(np.float32))).numpy().astype(np.float64)

        yield name, infer


def fit_source(cache, deadline):
    tick = perf_counter()
    if old["file_hash"](cache / "006a_cache_manifest.json") != pilot["MANIFEST_HASH"]:
        raise ValueError("Expected the historical verified EXP006A cache")
    index, vectors, manifest = old["load_cache"](cache)
    load_seconds = perf_counter() - tick
    text, image = vectors["minilm_text"], vectors["dinov2_image"]
    tests = text[4500:], image[900:]
    positives = old["relevance"](np.array([row["caption_classes"] for row in index[900:]]))
    hist = {exp: archive_table(exp, HASHES) for exp in ("006a", "007a", "007b")}
    frozen, rows, costs = [], [], []
    for seed in SEEDS:
        pilot["check_time"](deadline)
        idx = np.random.default_rng(seed).permutation(800)[:256]
        x, y = text[idx * 5], image[idx]
        tick = perf_counter()
        tx, im = old["fit_pca"](x), old["fit_pca"](y)
        pca_time = perf_counter() - tick
        if min(tx[1].shape[1], im[1].shape[1]) < D:
            raise ValueError("Source condition no longer rank valid")
        tick = perf_counter()
        a, b = project(tx, x), project(im, y)
        query, gallery = project(tx, tests[0]), project(im, tests[1])
        dev = project(tx, text[4000:4500]), np.repeat(project(im, image[800:900]), 5, axis=0)
        project_time = perf_counter() - tick
        tick = perf_counter()
        base = residual["FrozenBase"](a, b)
        maps = {"procrustes": (base.matrix, base.scale)}
        for method in ("ridge", "shuffled", "random_orthogonal"):
            maps[method] = old["fit_mapping"](method, a, b, seed, 256, D, 0, base.scale)
        linear_fit = perf_counter() - tick
        nets, extra = {}, {}
        for method in ("mlp", "mask_trained_mlp"):
            model, training = pilot["train"](method, a, b, seed, 0, deadline, [])
            nets[method] = model
            extra[method] = training
        model = residual["residual_model"]("residual_mlp", seed, 256)
        training, diagnostic = residual["train"](model, "residual_mlp", base, a, b, dev, seed, deadline, [], [])
        extra["residual_mlp"] = training
        nets["residual_mlp"] = model
        models = base, maps, nets
        tick = perf_counter()
        for name, predict in source_outputs(models, query):
            measured, _ = retrieval(predict(), gallery, positives)
            exp = "007a" if name in ("mlp", "mask_trained_mlp") else ("007b" if name == "residual_mlp" else "006a")
            historical = hist[exp][seed, name]
            delta = max(abs(measured[key] - float(historical[key])) for key in (*METRICS, "median_rank"))
            if delta > 1e-12:
                raise ValueError(f"Source {name} seed {seed} differs from EXP{exp} by {delta}")
            arrays = [value.detach().numpy() for value in nets[name].state_dict().values()] if name in nets else [maps[name][0]]
            pca_bytes = 8 * (len(tx[0]) + len(im[0])) * (1 + D)
            if name in nets:
                parameter_bytes = sum(array.nbytes for array in arrays)
                if name == "residual_mlp":
                    parameter_bytes += base.matrix.nbytes
            else:
                parameter_bytes = maps[name][0].nbytes + (8 if name != "ridge" else 0)
            rows.append({"seed": seed, "method": name, "history": exp, **measured,
                         "max_historical_quality_difference": delta, "map_sha256": identity_hash(arrays),
                         "pca_bytes": pca_bytes, "predictor_bytes": parameter_bytes})
        scoring = perf_counter() - tick
        costs.append({"seed": seed, "pca_fit_seconds": pca_time, "pca_projection_seconds": project_time,
                      "closed_form_fit_seconds": linear_fit, "source_comparison_seconds": scoring,
                      "residual_dev_seconds": diagnostic, **{f"{key}_fit_seconds": value for key, value in extra.items()},
                      "frozen_W_sha256": base.fingerprint(),
                      "projections_sha256": identity_hash((tx[0], tx[1][:, :D], im[0], im[1][:, :D]))})
        frozen.append((tx, im, models))
        print(f"Source seed {seed}: seven frozen maps match historical retrieval", flush=True)
    return frozen, rows, costs, {"source_cache_read_seconds": load_seconds,
                                 "historical_encoder_seconds": manifest["encoder_wall_seconds"],
                                 "historical_encoder_peak_rss_kib": manifest["encoder_peak_rss_kib"],
                                 "historical_cache_array_bytes": manifest["array_storage_bytes"]}


def score_target(cache, frozen, source_rows, deadline):
    tick = perf_counter()
    index, arrays, manifest = load_target(cache)
    cache_seconds = perf_counter() - tick
    text, image = arrays["minilm_text"], arrays["dinov2_image"]
    positives = old["relevance"](np.array([row["caption_classes"] for row in index[256:]]))
    test_x, test_y = text[1280:], image[256:]
    source_ref = {(row["seed"], row["method"]): row["recall_at_1"] for row in source_rows}
    rows, evidence = [], defaultdict(list)

    def record(name, fit_pairs, dim, seed, target_seed, predict, gallery, **cost):
        tick = perf_counter()
        predicted = predict()
        query_time = perf_counter() - tick
        tick = perf_counter()
        endpoints, grouped = retrieval(predicted, gallery, positives)
        source = source_ref.get((seed, name))
        rows.append({"method": name, "fit_pairs": fit_pairs, "dimension": dim, "source_seed": seed,
                     "target_seed": target_seed, "queries": len(positives), "gallery": positives.shape[1],
                     **endpoints, **cost, "prediction_seconds": query_time, "scoring_seconds": perf_counter() - tick,
                     "source_recall_at_1": source, "source_r1_retention": endpoints["recall_at_1"] / source if source else None})
        evidence[name, fit_pairs].append((seed, grouped))

    record("clip_native", 0, 512, 0, 0, lambda: arrays["clip_text"][1280:], arrays["clip_image"][256:])
    chance = analytic_chance(positives)
    for (seed, target_seed, (tx, im, models)) in zip(SEEDS, TARGET_SEEDS, frozen, strict=True):
        pilot["check_time"](deadline)
        tick = perf_counter()
        query, gallery = project(tx, test_x), project(im, test_y)
        train_x, train_y = project(tx, text[:1280:5]), project(im, image[:256])
        projection_time = perf_counter() - tick
        for name, predict in source_outputs(models, query):
            record(name, 0, D, seed, target_seed, predict, gallery, fixed_projection_seconds_shared=projection_time)
        order = np.random.default_rng(target_seed).permutation(256)
        for size in SIZES:
            pilot["check_time"](deadline)
            pair = order[:size]
            fx, fy = train_x[pair], train_y[pair]
            for name, strength in (("prior_0p1", LAMBDA), ("target_unit", 0.)):
                tick = perf_counter()
                matrix = prior_map(fx, fy, models[0].matrix, strength)
                fit = perf_counter() - tick
                record(name, size, D, seed, target_seed, lambda: unit(query) @ matrix, gallery,
                       adaptation_fit_seconds=fit, map_parameter_bytes=matrix.nbytes, lambda_prior=strength)
            tick = perf_counter()
            matrix, scale = old["procrustes"](fx, fy)
            fit = perf_counter() - tick
            record("target_unnormalized", size, D, seed, target_seed, lambda: (query @ matrix) * scale, gallery,
                   adaptation_fit_seconds=fit, map_parameter_bytes=matrix.nbytes + 8)
            from_target_x, from_target_y = text[5 * pair], image[pair]
            tick = perf_counter()
            pt, pi = old["fit_pca"](from_target_x), old["fit_pca"](from_target_y)
            dim = min(D, pt[1].shape[1], pi[1].shape[1])
            if not dim:
                raise ValueError("COCO target-only fit has zero centered PCA rank")
            pca_seconds = perf_counter() - tick
            tick = perf_counter()
            matrix, scale = old["procrustes"](project(pt, from_target_x, dim), project(pi, from_target_y, dim))
            fit = perf_counter() - tick
            tick = perf_counter()
            q, g = project(pt, test_x, dim), project(pi, test_y, dim)
            project_seconds = perf_counter() - tick
            record("target_pca", size, dim, seed, target_seed, lambda: (q @ matrix) * scale, g,
                   adaptation_fit_seconds=fit, target_pca_fit_seconds=pca_seconds,
                   target_pca_test_projection_seconds=project_seconds, map_parameter_bytes=matrix.nbytes + 8,
                   target_pca_bytes=8 * (len(pt[0]) + len(pi[0])) * (dim + 1))
        print(f"COCO source seed {seed} and target seed {target_seed}: complete", flush=True)
    rows.append({"method": "analytic_chance", "fit_pairs": 0, "source_seed": 0, "target_seed": 0,
                 "queries": len(positives), "gallery": positives.shape[1], **chance})
    return rows, evidence, {"target_cache_read_seconds": cache_seconds,
                            "target_encoder_wall_seconds": manifest["encoder_wall_seconds"],
                            "target_encoder_peak_rss_kib": manifest["encoder_peak_rss_kib"],
                            "target_cache_array_bytes": manifest["array_storage_bytes"],
                            "target_cache_total_bytes": sum(item.stat().st_size for item in cache.iterdir() if item.is_file())}


def bootstrap_weights():
    sample = np.random.default_rng(80831).integers(200, size=(5000, 200))
    weights = np.zeros((5000, 200))
    np.add.at(weights, (np.arange(5000)[:, None], sample), 1 / 200)
    return weights


def comparisons(evidence, weights, arm, controls):
    fitted = dict(evidence[arm])
    out = {}
    for name, size in controls:
        target = dict(evidence[name, size])
        values = {seed: fitted[seed] - target[seed] for seed in SEEDS}
        values["mean"] = np.mean(list(values.values()), axis=0)
        out[name] = [{"seed": seed, **{f"diff_{key}": float(v) for key, v in zip(METRICS, value.mean(0), strict=True)},
                      **old["intervals"](value, weights)} for seed, value in values.items()]
    return out


def summarize(rows, evidence):
    weights = bootstrap_weights()
    by_method = defaultdict(list)
    for row in rows:
        by_method[row["method"], row["fit_pairs"]].append(row)
    aggregate = []
    for (method, pairs), entries in by_method.items():
        fields = tuple(key for key in (*METRICS, "median_rank", "source_recall_at_1", "source_r1_retention")
                       if all(item.get(key) is not None for item in entries))
        grouped = evidence.get((method, pairs))
        agg = {"method": method, "fit_pairs": pairs, "seed_count": len(entries) if entries[0]["source_seed"] else 0,
               **{key: float(np.mean([r[key] for r in entries])) for key in fields}}
        if grouped:
            agg.update(old["intervals"](np.mean([scores for _, scores in grouped], axis=0), weights))
        if len(entries) > 1:
            agg.update({f"{key}_seed_sd": float(np.std([r[key] for r in entries], ddof=1)) for key in METRICS})
        aggregate.append(agg)
    transfer = comparisons(evidence, weights, ("procrustes", 0), (("shuffled", 0), ("random_orthogonal", 0)))
    adaptation = comparisons(evidence, weights, ("prior_0p1", 64),
                              (("target_unit", 64), ("procrustes", 0), ("target_unnormalized", 64), ("target_pca", 64)))
    transfer_r1 = next(r["recall_at_1"] for r in aggregate if r["method"] == "procrustes")
    transfer_gates = {"procrustes_R1_at_least_10_percent": transfer_r1 >= .10,
                      "beats_both_controls_each_seed": all(effect["diff_recall_at_1"] > 0
                                                           for values in transfer.values() for effect in values[:3])}
    adaptation_gates = {"beats_target_only_mean_by_2pp": adaptation["target_unit"][-1]["diff_recall_at_1"] >= .02,
                        "beats_target_only_each_seed": all(
                            v["diff_recall_at_1"] > 0 for v in adaptation["target_unit"][:3])}
    nonlinear = {name: comparisons(evidence, weights, (name, 0), (("procrustes", 0),))["procrustes"]
                 for name in ("ridge", "mlp", "mask_trained_mlp", "residual_mlp") if (name, 0) in evidence}
    return aggregate, {"exploratory_frozen_vs_procrustes": nonlinear, "transfer": {"passed": all(transfer_gates.values()), "criteria": transfer_gates,
                                    "recall_at_1": transfer_r1, "paired_effects": transfer},
                       "adaptation": {"passed": all(adaptation_gates.values()), "criteria": adaptation_gates,
                                      "paired_effects": adaptation}}


def plot(output, aggregate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_method = {(row["method"], row["fit_pairs"]): row for row in aggregate}
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    names = ("procrustes", "ridge", "mlp", "mask_trained_mlp", "residual_mlp",
             "shuffled", "random_orthogonal", "clip_native")
    labels = ("Procrustes", "Ridge", "Clean MLP", "Mask-trained MLP", "Residual MLP",
              "Shuffled pairs", "Random rotation", "Native CLIP")
    n = len(names)
    y = np.arange(n)
    target = np.array([100 * by_method[name, 0]["recall_at_1"] for name in names])
    lows = [100 * by_method[name, 0]["recall_at_1_ci_low"] for name in names]
    highs = [100 * by_method[name, 0]["recall_at_1_ci_high"] for name in names]
    xerr = np.maximum(0., np.stack([target - lows, highs - target]))
    source = [100 * by_method[name, 0]["source_recall_at_1"] for name in names[:-1]]
    axes[0].barh(y, target, xerr=xerr, color="#277b9a", capsize=2, label="COCO val")
    axes[0].scatter(source, y[:-1], marker="|", s=110, color="#9d421a", zorder=3, label="Flickr8k test")
    axes[0].axvline(10, ls=":", color="#475569", alpha=.8, label="10% transfer gate")
    axes[0].set_yticks(y, labels=labels)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Text-to-image Recall@1 (%)", title="Frozen source maps")
    axes[0].legend(fontsize="small", loc="lower right")

    for name, label in (("prior_0p1", "Source prior, λ=.1"), ("target_unit", "Target only, λ=0"),
                        ("target_unnormalized", "Target only, unnormalized"), ("target_pca", "Target-fit PCA")):
        results = [by_method[name, size] for size in SIZES]
        line, = axes[1].plot(SIZES, [100 * r["recall_at_1"] for r in results], marker="o", label=label)
        if name == "prior_0p1":
            axes[1].fill_between(SIZES, [100 * r["recall_at_1_ci_low"] for r in results],
                                 [100 * r["recall_at_1_ci_high"] for r in results], color=line.get_color(), alpha=.14)
    axes[1].axhline(target[0], ls="--", color="#374151", label="Zero-shot Procrustes")
    axes[1].set(xscale="log", xlabel="Paired COCO train images", ylabel="Text-to-image Recall@1 (%)",
                title="Few-shot adaptation")
    axes[1].set_xticks(SIZES, labels=SIZES)
    axes[1].minorticks_off()
    axes[1].legend(fontsize="small")
    for axis in axes:
        axis.grid(alpha=.18)
    figure.savefig(output / "008a_transfer.png", dpi=155)
    plt.close(figure)


HASHES = {
    "006a": residual["HISTORICAL"]["006a"],
    "007a": residual["HISTORICAL"]["007a"],
    "007b": "b8dbebc8b1b4a4ea2d0e47f99cdf00939fdee8101848f3839181c6db9e820610",
}


def main(args):
    args.output.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    with threadpool_limits(2):
        maps, source, costs, metadata = fit_source(args.source_cache, start + 1050)
        pilot["write_csv"](args.output / "008a_source_metrics.csv", source)
        pilot["write_csv"](args.output / "008a_source_fit_cost.csv", costs)
        metadata["source_replay_wall_seconds"] = perf_counter() - start
        if not args.source_only:
            encode_seconds = old["read_json"](args.target_cache / "008a_cache_manifest.json")["encoder_wall_seconds"]
            eval_deadline = start + max(0, 1200 - encode_seconds)
            rows, groups, target_cost = score_target(args.target_cache, maps, source, eval_deadline)
            summary, screen = summarize(rows, groups)
            pilot["write_csv"](args.output / "008a_metrics.csv", rows)
            pilot["write_csv"](args.output / "008a_aggregate.csv", summary)
            old["write_json"](args.output / "008a_screen.json", screen)
            plot(args.output, summary)
            metadata.update(target_cost)
            metadata["encoding_plus_evaluation_wall_seconds"] = encode_seconds + perf_counter() - start
            print({name: screen[name]["passed"] for name in ("transfer", "adaptation")}, flush=True)
    old["write_json"](args.output / "008a_cost.json", metadata | {
        "evaluation_wall_seconds": perf_counter() - start, "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
        "source_only": args.source_only, "threads": 2, "device": "cpu",
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, default=ROOT / "cache/006a")
    parser.add_argument("--target-cache", type=Path, default=ROOT / "cache/008a")
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
