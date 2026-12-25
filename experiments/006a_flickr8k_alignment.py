"""Replay EXP006A from verified numerical caches, without encoders or source data."""
import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
from itertools import product
import json
from math import comb
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

SEEDS = (60611, 60612, 60613)
SIZES = (16, 64, 128, 256, 800)
DIMS = (8, 16, 32, 64, 128)
DIRECTIONS = ("text_to_image", "image_to_text")
METHODS = ("procrustes", "ridge", "pca_only", "random_orthogonal", "shuffled")
METRICS = ("recall_at_1", "recall_at_5", "recall_at_10", "mrr", "map")
SHAPES = {"dinov2_image": (1100, 384), "minilm_text": (5500, 384),
          "clip_image": (1100, 512), "clip_text": (5500, 512)}
SPLITS = ("train",) * 800 + ("dev",) * 100 + ("test",) * 200


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, values):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(values, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_cache(cache):
    manifest = read_json(cache / "006a_cache_manifest.json")
    index_path = cache / "006a_index.json"
    sha = file_hash(index_path)
    if sha != manifest["index_sha256"] or set(manifest["arrays"]) != set(SHAPES):
        raise ValueError("Index hash or array list mismatch")
    index = read_json(index_path)
    if tuple(row["split"] for row in index) != SPLITS:
        raise ValueError("Unexpected split counts or ordering")
    for field in ("source_id_sha256", "decoded_rgb_sha256"):
        if len({row[field] for row in index}) != len(index):
            raise ValueError(f"Unexpected duplicate {field}")
    groups = {}
    for row in index:
        if len(row["caption_classes"]) != 5:
            raise ValueError("Expected five numbered caption classes per image")
        for number in row["caption_classes"]:
            if groups.setdefault(number, row["split"]) != row["split"]:
                raise ValueError("Cross-split caption overlap")
    vectors = {}
    for key, shape in SHAPES.items():
        item = manifest["arrays"][key]
        path = cache / f"{key}.npy"
        if (item["path"] != path.name or item["index_sha256"] != sha
                or path.stat().st_size != item["bytes"] or file_hash(path) != item["sha256"]):
            raise ValueError(f"Cache verification failed: {key}")
        array = np.load(path, allow_pickle=False)
        if (array.shape != shape or list(shape) != item["shape"] or array.dtype != np.float32
                or item["dtype"] != "float32" or not np.isfinite(array).all()
                or np.any(np.linalg.norm(array, axis=1) == 0)):
            raise ValueError(f"Unexpected array values, shape, or dtype: {key}")
        vectors[key] = array.astype(np.float64)
    return index, vectors, manifest


def normalize(array):
    lengths = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.where(lengths > 0, lengths, 1)


def relevance(caption_classes):
    flat = caption_classes.reshape(-1)
    return np.any(flat[:, None, None] == caption_classes[None, :, :], axis=2)


def rank_scores(scores):
    return np.argsort(-scores, axis=1, kind="stable")


def query_metrics(order, positives):
    hits = np.take_along_axis(positives, order, axis=1)
    if not np.all(hits.any(1)):
        raise ValueError("Every query needs a relevant candidate")
    first = hits.argmax(axis=1) + 1
    precisions = hits.cumsum(axis=1) / np.arange(1, hits.shape[1] + 1)
    values = np.column_stack(
        [first <= k for k in (1, 5, 10)] + [1 / first, (precisions * hits).sum(1) / hits.sum(1)]
    )
    return values, first


def fit_pca(array):
    mean = array.mean(axis=0)
    _, singular, basis = np.linalg.svd(array - mean, full_matrices=False)
    rank = int(np.count_nonzero(singular > singular[0] * max(array.shape) * np.finfo(array.dtype).eps))
    basis = basis[:rank]
    largest = np.argmax(np.abs(basis), axis=1)
    signs = np.sign(basis[np.arange(rank), largest])
    return mean, (basis * signs[:, None]).T


def procrustes(source, target):
    u, singular, vt = np.linalg.svd(source.T @ target, full_matrices=False)
    return u @ vt, float(singular.sum() / np.square(source).sum())


def control_rng(seed, fit_size, dimension, direction, control):
    return np.random.default_rng(np.random.SeedSequence([60621, seed, fit_size, dimension, direction, control]))


def derangement(rng, size):
    order = rng.permutation(size)
    partners = np.empty_like(order)
    partners[order] = np.roll(order, 1)
    return partners


def fit_mapping(name, source, target, seed, fit_size, dimension, direction, paired_scale):
    if name == "procrustes":
        return procrustes(source, target)
    if name == "ridge":
        x, y = normalize(source), normalize(target)
        return np.linalg.solve(x.T @ x + np.eye(dimension), x.T @ y), 1.0
    if name == "pca_only":
        return None, 1.0
    if name == "random_orthogonal":
        rng = control_rng(seed, fit_size, dimension, direction, 0)
        q, r = np.linalg.qr(rng.normal(size=(dimension, dimension)))
        return q * np.sign(np.diag(r)), paired_scale
    rng = control_rng(seed, fit_size, dimension, direction, 1)
    return procrustes(source, target[derangement(rng, fit_size)])


def chance_expected(positives):
    count = positives.shape[1]
    multiplicities = positives.sum(1)
    return {
        f"analytic_chance_recall_at_{k}": float(np.mean([
            1 - comb(count - int(p), min(k, count)) / comb(count, min(k, count))
            for p in multiplicities
        ]))
        for k in (1, 5, 10)
    }


def group_values(values, direction):
    if direction == "text_to_image":
        return values.reshape(-1, 5, len(METRICS)).mean(axis=1)
    return values


def bootstrap_weights(count, repeats=5000):
    draws = np.random.default_rng(60631).integers(count, size=(repeats, count))
    weights = np.zeros((repeats, count), dtype=np.float64)
    np.add.at(weights, (np.arange(repeats)[:, None], draws), 1 / count)
    return weights


def intervals(grouped, weights):
    bounds = np.percentile(weights @ grouped, [2.5, 97.5], axis=0).T
    return {f"{metric}_{suffix}": float(value)
            for metric, pair in zip(METRICS, bounds, strict=True)
            for suffix, value in zip(("ci_low", "ci_high"), pair, strict=True)}


def rsa(image, text):
    image = normalize(image)
    centroids = normalize(normalize(text).reshape(len(image), 5, -1).mean(axis=1))
    upper = np.triu_indices(len(image), k=1)
    return float(spearmanr((image @ image.T)[upper], (centroids @ centroids.T)[upper]).statistic)


def record(rows, evidence, direction_code, name, order, positives, timing, seed=0, size=0, dim=0, **cost):
    values, ranks = query_metrics(order, positives)
    direction = DIRECTIONS[direction_code]
    row = {
        "direction": direction, "method": name, "seed": seed, "fit_pairs": size, "dimension": dim,
        "queries": len(positives), "gallery": positives.shape[1], "mean_positives": positives.sum(1).mean(),
        **dict(zip(METRICS, values.mean(axis=0), strict=True)), "median_rank": float(np.median(ranks)),
        **cost, "scoring_seconds": timing,
    }
    rows.append(row)
    evidence[(direction, name, size, dim)].append((row, group_values(values, direction)))


def evaluate(cache):
    index, vectors, manifest = load_cache(cache)
    text, image = vectors["minilm_text"], vectors["dinov2_image"]
    test_image, test_text = image[900:], text[4500:]
    tests = (test_text, test_image)
    base_relevance = relevance(np.array([row["caption_classes"] for row in index[900:]]))
    positives = (base_relevance, base_relevance.T)
    rows, skipped, evidence = [], [], defaultdict(list)

    for seed, size in product(SEEDS, SIZES):
        paired = np.random.default_rng(seed).permutation(800)[:size]
        fit = (text[5 * paired], image[paired])
        start = perf_counter()
        fitted = tuple(fit_pca(modality) for modality in fit)
        pca_seconds = perf_counter() - start
        ranks = tuple(basis.shape[1] for _, basis in fitted)
        for dim in DIMS:
            if dim > min(ranks):
                skipped.append({"seed": seed, "fit_pairs": size, "dimension": dim,
                                "text_rank": ranks[0], "image_rank": ranks[1]})
                continue
            start = perf_counter()
            coords = tuple((train - mean) @ basis[:, :dim] for train, (mean, basis) in zip(fit, fitted))
            heldout = tuple((test - mean) @ basis[:, :dim] for test, (mean, basis) in zip(tests, fitted))
            projected_seconds = perf_counter() - start
            pca_parameters = sum(len(mean) + len(mean) * dim for mean, _ in fitted)
            for direct in range(2):
                source, target = coords[direct], coords[1 - direct]
                scale = None
                for name in METHODS:
                    start = perf_counter()
                    mapping, scale_out = fit_mapping(name, source, target, seed, size, dim, direct, scale)
                    fit_seconds = perf_counter() - start
                    if name == "procrustes":
                        scale = scale_out
                        scale_fit_seconds = fit_seconds
                    start = perf_counter()
                    query = heldout[direct]
                    if mapping is not None:
                        query = (query @ mapping) * scale_out
                    order = rank_scores(normalize(query) @ normalize(heldout[1 - direct]).T)
                    scoring_seconds = perf_counter() - start
                    mapping_params = 0 if mapping is None else mapping.size + int(name != "ridge")
                    record(
                        rows, evidence, direct, name, order, positives[direct], scoring_seconds, seed, size, dim,
                        pca_fit_seconds_shared=pca_seconds, pca_projection_seconds_shared=projected_seconds,
                        map_fit_seconds=fit_seconds,
                        reference_scale_fit_seconds=scale_fit_seconds if name == "random_orthogonal" else 0,
                        pca_parameters=pca_parameters, map_parameters=mapping_params,
                        projection_and_map_bytes=8 * (pca_parameters + mapping_params),
                    )

    clip_image, clip_text = vectors["clip_image"][900:], vectors["clip_text"][4500:]
    for direct, pair in enumerate(((clip_text, clip_image), (clip_image, clip_text))):
        start = perf_counter()
        order = rank_scores(normalize(pair[0]) @ normalize(pair[1]).T)
        record(rows, evidence, direct, "clip_native", order, positives[direct], perf_counter() - start, dim=512)
        start = perf_counter()
        rng = np.random.default_rng(np.random.SeedSequence([60621, direct, 2]))
        order = np.array([rng.permutation(positives[direct].shape[1]) for _ in positives[direct]])
        record(rows, evidence, direct, "chance", order, positives[direct], perf_counter() - start,
               **chance_expected(positives[direct]))

    weights = bootstrap_weights(200)
    aggregate = []
    for (direction, name, size, dim), samples in evidence.items():
        seed_rows, grouped = zip(*samples, strict=True)
        averaged = np.mean(grouped, axis=0)
        aggregate.append({
            "direction": direction, "method": name, "fit_pairs": size, "dimension": dim,
            "seed_count": len(seed_rows) if size else 0,
            **dict(zip(METRICS, averaged.mean(axis=0), strict=True)),
            **intervals(averaged, weights),
            **({f"{metric}_seed_sd": float(np.std([row[metric] for row in seed_rows], ddof=1))
               for metric in METRICS} if size else {}),
        } | {
            "mean_seed_median_rank": float(np.mean([row["median_rank"] for row in seed_rows])),
        })

    screen = primary_screen(evidence, weights)
    other = {"independent_rsa": rsa(test_image, test_text), "clip_rsa": rsa(clip_image, clip_text),
             "rsa_pairs": comb(200, 2), "primary": screen}
    return rows, aggregate, skipped, other, manifest


def primary_screen(evidence, weights):
    arms = {name: evidence[("text_to_image", name, 256, 64)] for name in METHODS}
    procrustes_rows = arms["procrustes"]
    paired = []
    for name in ("shuffled", "random_orthogonal"):
        deltas = []
        for (base, a), (control, b) in zip(procrustes_rows, arms[name], strict=True):
            if base["seed"] != control["seed"]:
                raise ValueError("Controls must match the primary seed")
            deltas.append(a - b)
            paired.append({"control": name, "seed": base["seed"],
                           "primary_recall_at_1": base["recall_at_1"], "control_recall_at_1": control["recall_at_1"],
                           "difference_recall_at_1": float((a - b).mean(axis=0)[0]),
                           **intervals(a - b, weights)})
        average = np.mean(deltas, axis=0)
        paired.append({"control": name, "seed": "mean", "difference_recall_at_1": float(average.mean(0)[0]),
                       **intervals(average, weights)})
    mean = float(np.mean([row["recall_at_1"] for row, _ in procrustes_rows]))
    shuffled = float(np.mean([row["recall_at_1"] for row, _ in arms["shuffled"]]))
    gates = {"mean_recall_at_least_10_percent": mean >= .10, "at_least_twice_shuffled": mean >= 2 * shuffled,
             "positive_vs_both_controls_on_every_seed": all(row["difference_recall_at_1"] > 0 for row in paired)}
    return {
        "passed": all(gates.values()), "criteria": gates, "recall_at_1": mean, "shuffled_recall_at_1": shuffled,
        "clip_gap_recall_at_1": float(evidence[("text_to_image", "clip_native", 0, 512)][0][0]["recall_at_1"] - mean),
        "paired_bootstrap": paired,
    }


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot(path, aggregate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    labels = {"procrustes": "Procrustes", "ridge": "Ridge", "pca_only": "PCA only", "random_orthogonal": "Random map",
              "shuffled": "Shuffled pairs", "clip_native": "Native CLIP", "chance": "Sampled chance"}
    for panel, direction in zip(panels, DIRECTIONS, strict=True):
        for name in METHODS:
            points = [row for row in aggregate if row["direction"] == direction
                      and row["method"] == name and row["dimension"] == 64]
            x = [row["fit_pairs"] for row in points]
            y = [100 * row["recall_at_1"] for row in points]
            line, = panel.plot(x, y, marker="o", label=labels[name])
            if name == "procrustes":
                panel.fill_between(x, [100 * row["recall_at_1_ci_low"] for row in points],
                                   [100 * row["recall_at_1_ci_high"] for row in points], alpha=.14,
                                   color=line.get_color())
        for name, style in (("clip_native", "--"), ("chance", ":")):
            row = next(row for row in aggregate if row["direction"] == direction and row["method"] == name)
            panel.axhline(100 * row["recall_at_1"], ls=style, color="#374151", label=labels[name])
        if direction == "text_to_image":
            panel.axhline(10, color="#8490a0", alpha=.6, linestyle="-.", label="10% primary gate")
        panel.set_xscale("log")
        panel.set_xticks([128, 256, 800], labels=["128", "256", "800"])
        panel.set(xlabel="Paired train images (64-dimensional projections)",
                  title=direction.replace("_", " ").capitalize())
        panel.grid(alpha=.2)
    panels[0].set_ylabel("Held-out Recall@1 (%)")
    panels[0].legend(loc="upper left", fontsize="small", ncol=2)
    fig.suptitle("Flickr8k retrieval with frozen encoders · EXP006A")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_grid(path, aggregate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    maximum = max(100 * row["recall_at_1"] for row in aggregate if row["method"] == "procrustes")
    for panel, direction in zip(panels, DIRECTIONS, strict=True):
        grid = np.full((len(DIMS), len(SIZES)), np.nan)
        for row in aggregate:
            if row["direction"] == direction and row["method"] == "procrustes":
                grid[DIMS.index(row["dimension"]), SIZES.index(row["fit_pairs"])] = 100 * row["recall_at_1"]
        image = panel.imshow(grid, cmap="viridis", vmin=0, vmax=maximum, aspect="auto", origin="lower")
        for (i, j), value in np.ndenumerate(grid):
            if np.isfinite(value):
                panel.text(j, i, f"{value:.1f}", ha="center", va="center",
                           color="white" if value < maximum * .55 else "#192038")
        panel.set_xticks(range(len(SIZES)), SIZES)
        panel.set_yticks(range(len(DIMS)), DIMS)
        panel.set(xlabel="Paired train images", ylabel="PCA dimension",
                  title=direction.replace("_", " ").capitalize())
    fig.colorbar(image, ax=panels, label="Held-out Recall@1 (%)", shrink=.83)
    fig.suptitle("Scaled Orthogonal Procrustes · mean over three fit seeds")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(cache, output):
    output.mkdir(exist_ok=True, parents=True)
    started = perf_counter()
    with threadpool_limits(limits=2):
        rows, aggregate, skipped, other, manifest = evaluate(cache)
    write_csv(output / "006a_metrics.csv", rows)
    write_csv(output / "006a_aggregate.csv", aggregate)
    write_csv(output / "006a_skipped.csv", skipped)
    write_json(output / "006a_screen.json", other)
    plot(output / "006a_alignment.png", aggregate)
    plot_grid(output / "006a_procrustes_grid.png", aggregate)
    elapsed = perf_counter() - started
    write_json(output / "006a_evaluation_cost.json", {
        "evaluation_wall_seconds": elapsed, "evaluation_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
        "encoding_plus_evaluation_seconds": elapsed + manifest["encoder_wall_seconds"],
        "evaluation_rows": len(rows), "aggregate_rows": len(aggregate), "skipped_configurations": len(skipped),
        "budget_seconds": 1200, "device": "cpu", "blas_thread_limit": 2,
    })
    print(f"{len(rows)} rows, {len(skipped)} rank skips, primary pass={other['primary']['passed']}, "
          f"evaluation wall={elapsed:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    main(arguments.cache, arguments.output)
