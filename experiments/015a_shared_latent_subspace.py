"""Offline shared-subspace retrieval on the pinned EXP006A/EXP008A numerical caches."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
import subprocess
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BASE = "revision-withheld"
PROTOCOL = "revision-withheld"
SEEDS = (60611, 60612, 60613)
DIMS = (8, 16, 32, 64, 128)
SIZES = (64, 128, 256, 800)
PRIMARY = (256, 32)
METHODS = ("M1", "M2", "M3", "M4", "M5", "M6")
SCORE_ORDER = ("M1", "M2", "M3", "M6", "M5", "M4")
RIDGE_GRID = (10., 1., .1, .01)
GRID = {"M1": (None,), "M2": RIDGE_GRID, "M3": (1., .1, .01, .001), "M4": (None,), "M5": RIDGE_GRID}
METRICS = ("recall_at_1", "recall_at_5", "recall_at_10", "mrr", "map", "median_rank")
TOL = 1e-12
EPS = np.finfo(np.float64).eps
BUDGET = 4 * 3600


class RankSkip(ValueError):
    """A dimension exceeds the numerical rank under the registered rule."""

    def __init__(self, rank, kind):
        self.rank = rank
        super().__init__(f"{kind} numerical rank {rank} below requested dimension")


class BudgetExceeded(RuntimeError):
    pass


def check_time(deadline):
    if perf_counter() >= deadline:
        raise BudgetExceeded("Four-hour CPU wall-clock maximum reached")


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def numerical_rank(singular, shape):
    return int(np.count_nonzero(singular > singular[0] * max(shape) * EPS)) if singular.size else 0


@dataclass
class View:
    mean: np.ndarray
    basis: np.ndarray
    scores: np.ndarray
    variances: np.ndarray

    @property
    def rank(self):
        return self.basis.shape[1]


def view(values):
    mean = values.mean(axis=0)
    centered = values - mean
    _, singular, right = np.linalg.svd(centered, full_matrices=False)
    rank = numerical_rank(singular, values.shape)
    right = right[:rank]
    axis = np.argmax(np.abs(right), axis=1)
    signs = np.sign(right[np.arange(rank), axis])
    basis = (right * signs[:, None]).T
    return View(mean, basis, centered @ basis, singular[:rank] ** 2 / (len(values) - 1))


def training_order(seed, size):
    return np.random.default_rng(seed).permutation(800)[:size]


def folds(order):
    if len(order) < 3 or len(np.unique(order)) != len(order):
        raise ValueError("Folds require distinct original training image positions")
    splits = np.array_split(order, 3)
    return [(np.concatenate([part for j, part in enumerate(splits) if j != i]), valid)
            for i, valid in enumerate(splits)]


def rng_for(seed, size, dim, fold, stream):
    return np.random.default_rng(np.random.SeedSequence([15051, seed, size, dim, fold, stream]))


def shuffled_indices(rng, n):
    order = rng.permutation(n)
    partners = np.empty_like(order)
    partners[order] = np.roll(order, 1)
    if not np.array_equal(np.sort(partners), np.arange(n)) or np.any(partners == np.arange(n)):
        raise ValueError("Shuffled control failed the verifiable derangement check")
    return partners


def qr_projection(rng, width, dim):
    q, r = np.linalg.qr(rng.standard_normal((width, dim)), mode="reduced")
    return q * np.where(np.diag(r) < 0, -1., 1.)


def ridge(train_x, train_y, lam):
    x, y = unit(train_x), unit(train_y)
    return np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ y)


@dataclass
class Fitted:
    x_mean: np.ndarray
    y_mean: np.ndarray
    x_projection: np.ndarray
    y_projection: np.ndarray
    mapping: np.ndarray | None = None
    scale: np.ndarray | None = None
    normalize_before_map: bool = False

    def project(self, x, y):
        query = (x - self.x_mean) @ self.x_projection
        if self.mapping is not None:
            query = (unit(query) if self.normalize_before_map else query) @ self.mapping
        if self.scale is not None:
            query = query * self.scale
        return query, (y - self.y_mean) @ self.y_projection

    def storage(self):
        arrays = {"means": (self.x_mean, self.y_mean),
                  "projections": (self.x_projection, self.y_projection),
                  "mapping": tuple(a for a in (self.mapping, self.scale) if a is not None)}
        counts = {f"{k}_bytes": sum(a.nbytes for a in group) for k, group in arrays.items()}
        return {"parameters": sum(a.size for group in arrays.values() for a in group),
                "fitted_bytes": sum(counts.values()), **counts,
                "standalone_whitening_bytes": 0}


def shared_directions(x, y, dim, lam, partners):
    x_axes, y_axes = x.scores, y.scores if partners is None else y.scores[partners]
    cross = (x_axes.T @ y_axes) / (len(x_axes) - 1)
    if lam is None:
        x_scale, y_scale = np.ones(x.rank), np.ones(y.rank)
        conditions = (x.variances[0] / x.variances[-1], y.variances[0] / y.variances[-1])
    else:
        x_var = x.variances + lam * x.variances.sum() / x.mean.size
        y_var = y.variances + lam * y.variances.sum() / y.mean.size
        x_scale, y_scale = 1 / np.sqrt(x_var), 1 / np.sqrt(y_var)
        conditions = (x_var[0] / x_var[-1], y_var[0] / y_var[-1])
    coupled = (x_scale[:, None] * cross) * y_scale[None, :]
    u, singular, vt = np.linalg.svd(coupled, full_matrices=False)
    rank = numerical_rank(singular, coupled.shape)
    if dim > rank:
        raise RankSkip(rank, "coupled")
    return (x.basis @ (x_scale[:, None] * u[:, :dim]),
            y.basis @ (y_scale[:, None] * vt[:dim].T), rank, conditions, float(singular[dim - 1]))


def fit(method, x, y, train_x, train_y, seed, size, dim, fold, lam):
    rank = min(x.rank, y.rank)
    if dim > rank:
        raise RankSkip(rank, "centered")
    diagnostics = {
        "text_rank": x.rank, "image_rank": y.rank, "coupled_rank": None,
        "text_condition": float(x.variances[0] / x.variances[dim - 1]),
        "image_condition": float(y.variances[0] / y.variances[dim - 1]),
        "last_coupled_singular": None, "shuffle_sha256": None, "shuffle_fixed_points": None,
    }
    if method in ("M3", "M4", "M6"):
        partners = None
        if method == "M6":
            partners = shuffled_indices(rng_for(seed, size, dim, fold, 2), len(train_x))
            diagnostics.update(shuffle_sha256=fingerprint(partners), shuffle_fixed_points=0)
        px, py, coupled, conds, last = shared_directions(x, y, dim, lam, partners)
        diagnostics.update(coupled_rank=coupled, text_condition=float(conds[0]),
                           image_condition=float(conds[1]), last_coupled_singular=last)
        return Fitted(x.mean, y.mean, px, py), diagnostics

    px, py = x.basis[:, :dim], y.basis[:, :dim]
    sx, sy = x.scores[:, :dim], y.scores[:, :dim]
    if method == "M5":
        px = qr_projection(rng_for(seed, size, dim, fold, 0), train_x.shape[1], dim)
        py = qr_projection(rng_for(seed, size, dim, fold, 1), train_y.shape[1], dim)
        sx, sy = (train_x - x.mean) @ px, (train_y - y.mean) @ py
    if method == "M1":
        u, s, vt = np.linalg.svd(sx.T @ sy, full_matrices=False)
        return Fitted(x.mean, y.mean, px, py, u @ vt, np.array(s.sum() / np.square(sx).sum())), diagnostics
    if method not in ("M2", "M5"):
        raise ValueError(f"Unknown method {method}")
    return Fitted(x.mean, y.mean, px, py, ridge(sx, sy, lam), normalize_before_map=True), diagnostics


def retrieval(helpers, query, gallery, positives):
    if not np.isfinite(query).all() or not np.isfinite(gallery).all():
        raise ValueError("Nonfinite retrieval embeddings")
    rank = helpers["rank_scores"](unit(query) @ unit(gallery).T)
    values, first = helpers["query_metrics"](rank, positives)
    results = dict(zip(METRICS, [*map(float, values.mean(axis=0)), float(np.median(first))], strict=True))
    return results, values


def fingerprint(value):
    return sha256(np.asarray(value, dtype="<i8").tobytes()).hexdigest()


class Log:
    def __init__(self, path, fields=None):
        self.path = path
        self.fields = fields
        if fields:
            with path.open("x", newline="") as stream:
                csv.DictWriter(stream, fields).writeheader()

    def add(self, row):
        first = self.fields is None
        if first:
            self.fields = list(row)
        with self.path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, self.fields)
            if first:
                writer.writeheader()
            writer.writerow(row)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def optimal(scored):
    # Candidates are traversed in registered tie order.
    best = None
    for candidate in scored:
        if best is None or candidate["recall_at_1"] > best["recall_at_1"] + TOL:
            best = candidate
        elif (abs(candidate["recall_at_1"] - best["recall_at_1"]) <= TOL
              and candidate["mrr"] > best["mrr"] + TOL):
            best = candidate
    return best


def conditions():
    priority = [PRIMARY, *((256, d) for d in DIMS if d != 32),
                *((n, 32) for n in SIZES if n != 256)]
    return priority + [(n, d) for n in SIZES for d in DIMS if (n, d) not in priority]


def prepare_validation(helpers, source, seed, size):
    text, image, classes = source
    result = []
    for fit_ids, val_ids in folds(training_order(seed, size)):
        if np.intersect1d(fit_ids, val_ids).size:
            raise ValueError("Flickr8k image identity overlaps validation and fit")
        x, y = text[fit_ids * 5], image[fit_ids]
        queries = text[(val_ids[:, None] * 5 + np.arange(5)).ravel()]
        result.append((view(x), view(y), x, y, queries, image[val_ids], helpers["relevance"](classes[val_ids])))
    return result


def skip(log, phase, seed, size, dim, method, fold, lam, error):
    log.add(dict(phase=phase, seed=seed, pairs=size, dimension=dim, method=method,
                 fold=fold, regularization=lam, rank=getattr(error, "rank", None), reason=str(error)))


def validation_lock(helpers, source, output, skipped, deadline):
    trial_log = Log(output / "015a_validation.csv")
    choices = {}
    source_splits = {}
    for size, dim in conditions():
        for seed in SEEDS:
            check_time(deadline)
            train = training_order(seed, size)
            fold_ids = folds(train)
            if (size, seed) not in source_splits:
                source_splits[size, seed] = dict(
                    pairs=size, seed=seed, ordered_pairs_sha256=fingerprint(train),
                    folds=[dict(fit_count=len(a), validation_count=len(b), fit_sha256=fingerprint(a),
                                validation_sha256=fingerprint(b)) for a, b in fold_ids],
                )
            prepared = prepare_validation(helpers, source, seed, size)
            invalid = next(((fold, min(x.rank, y.rank)) for fold, (x, y, *_) in enumerate(prepared)
                            if dim > min(x.rank, y.rank)), None)
            if invalid:
                fold, rank = invalid
                for method in METHODS:
                    skip(skipped, "validation", seed, size, dim, method, fold, None, RankSkip(rank, "centered"))
                continue
            for method, grid in GRID.items():
                scored = []
                for lam in grid:
                    check_time(deadline)
                    folds_scored = []
                    for fold, (x, y, raw_x, raw_y, queries, gallery, positives) in enumerate(prepared):
                        t = perf_counter()
                        try:
                            fitted, diag = fit(method, x, y, raw_x, raw_y, seed, size, dim, fold, lam)
                        except RankSkip as error:
                            skip(skipped, "validation", seed, size, dim, method, fold, lam, error)
                            break
                        fit_seconds = perf_counter() - t
                        summary, _ = retrieval(helpers, *fitted.project(queries, gallery), positives)
                        row = dict(seed=seed, pairs=size, dimension=dim, method=method, fold=fold,
                                   regularization=lam, queries=len(queries), fit_seconds_excluding_view_svd=fit_seconds,
                                   seconds=perf_counter() - t, **summary, **diag)
                        folds_scored.append(row)
                        trial_log.add(row)
                    if len(folds_scored) == 3:
                        scored.append(dict(regularization=lam, **{
                            key: float(np.average([row[key] for row in folds_scored],
                                                  weights=[row["queries"] for row in folds_scored]))
                            for key in ("recall_at_1", "mrr")
                        }))
                winner = optimal(scored)
                if winner is not None:
                    choices[seed, size, dim, method] = winner
                else:
                    skip(skipped, "selection", seed, size, dim, method, None, None,
                         ValueError("No rank-valid hyperparameter across all folds"))
                    if method == "M3":
                        skip(skipped, "selection", seed, size, dim, "M6", None, None,
                             ValueError("Paired CCA selection unavailable"))
    finalists = []
    for method in ("M1", "M2"):
        rows = [choices[seed, *PRIMARY, method] for seed in SEEDS]
        finalists.append(dict(method=method, **{k: float(np.mean([r[k] for r in rows]))
                                               for k in ("recall_at_1", "mrr")}))
    for seed in SEEDS:
        if (seed, *PRIMARY, "M3") not in choices:
            raise ValueError(f"Primary CCA configuration invalid for seed {seed}")
    baseline = optimal(finalists)["method"]
    lock = {"baseline": baseline, "primary_validation": finalists, "cohort": "Flickr8k train only",
            "cohort_scoring_order": "validation lock before loading COCO",
            "pair_and_fold_fingerprints": list(source_splits.values()),
            "choices": [dict(seed=k[0], pairs=k[1], dimension=k[2], method=k[3], **v)
                        for k, v in sorted(choices.items())]}
    write_json(output / "015a_selection.json", lock)
    return baseline, choices


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def archive_hashes(domain):
    raw = git("show", f"{BASE}:manifests/{domain}_SHA256SUMS")
    return dict((path, digest) for digest, path in (line.split("  ", 1) for line in raw.decode().splitlines()))


def check_fingerprint(local, name, expected, evidence):
    with local.open("rb") as stream:
        data = stream.read()
    digest = sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"Historical byte fingerprint mismatch: {name}")
    evidence[name] = {"sha256": digest, "bytes": len(data)}


def verify_inputs(domain, cache, evidence):
    table = archive_hashes(domain)
    prefix = f"cache/{domain}/"
    names = sorted(name for name in table if name.startswith(prefix))
    if len(names) != 6:
        raise ValueError(f"Unexpected archived file inventory for {domain}")
    for name in names:
        check_fingerprint(cache / Path(name).name, name, table[name], evidence)
    provenance = ("manifests/006a_dataset_manifest.json", "manifests/006a_model_manifest.json") if domain == "006a" else (
        "manifests/008a_dataset.json", "results/008a_metrics.csv",
    )
    for name in provenance:
        value = git("show", f"{BASE}:{name}")
        expected = sha256(value).hexdigest()
        if name in table and expected != table[name]:
            raise ValueError(f"Inconsistent pinned provenance: {name}")
        check_fingerprint(ROOT / name, name, expected, evidence)
    evidence[f"manifests/{domain}_SHA256SUMS"] = {
        "sha256": sha256(git("show", f"{BASE}:manifests/{domain}_SHA256SUMS")).hexdigest(),
        "revision": BASE,
    }


def historical_parity(transfer, source, target, output):
    helpers = transfer["old"]
    x, y, _ = source
    q, g, positive = target
    with (ROOT / "results/008a_metrics.csv").open(newline="") as stream:
        archived = {int(row["source_seed"]): row for row in csv.DictReader(stream)
                    if row["method"] == "procrustes" and row["fit_pairs"] == "0" and row["dimension"] == "64"}
    if set(archived) != set(SEEDS):
        raise ValueError("Unexpected historical parity conditions")
    parity = Log(output / "015a_parity.csv")
    measured_seeds = {}
    maximum = 0.
    for seed in SEEDS:
        pair = training_order(seed, 256)
        train_x, train_y = x[pair * 5], y[pair]
        xp, yp = helpers["fit_pca"](train_x), helpers["fit_pca"](train_y)
        project = transfer["project"]
        matrix, scale = helpers["procrustes"](project(xp, train_x), project(yp, train_y))
        metrics, _ = transfer["retrieval"]((project(xp, q) @ matrix) * scale, project(yp, g), positive)
        measured_seeds[str(seed)] = metrics["recall_at_1"]
        for name in METRICS:
            expected = float(archived[seed][name])
            delta = abs(metrics[name] - expected)
            maximum = max(maximum, delta)
            parity.add(dict(seed=seed, metric=name, archived=expected, measured=metrics[name],
                            absolute_error=delta, tolerance=TOL, passed=delta <= TOL))
    if maximum > TOL:
        raise ValueError(f"EXP008A historical parity failed, maximum absolute error {maximum:.17g}")
    return {"status": "PASS", "rows": len(SEEDS) * len(METRICS), "max_absolute_error": maximum,
            "recall_at_1": measured_seeds, "mean_recall_at_1": float(np.mean(list(measured_seeds.values())))}


def evaluate(helpers, source, target, choices, output, skipped, deadline):
    metrics = Log(output / "015a_metrics.csv")
    groups = Log(output / "015a_primary_groups.csv")
    predictions = defaultdict(dict)
    x, y, _ = source
    queries, gallery, relevance = target
    for size, dim in conditions():
        for method in SCORE_ORDER:
            for seed in SEEDS:
                check_time(deadline)
                key = (seed, size, dim, "M3" if method == "M6" else method)
                if key not in choices:
                    continue
                lam = choices[key]["regularization"]
                tick = perf_counter()
                indices = training_order(seed, size)
                a, b = x[indices * 5], y[indices]
                try:
                    fitted, diag = fit(method, view(a), view(b), a, b, seed, size, dim, 3, lam)
                except RankSkip as error:
                    skip(skipped, "refit", seed, size, dim, method, 3, lam, error)
                    if (size, dim) == PRIMARY:
                        raise
                    continue
                fit_time = perf_counter() - tick
                tick = perf_counter()
                predicted, projected = fitted.project(queries, gallery)
                projection_time = perf_counter() - tick
                tick = perf_counter()
                scores, values = retrieval(helpers, predicted, projected, relevance)
                retrieval_time = perf_counter() - tick
                metrics.add(dict(
                    method=method, pairs=size, dimension=dim, seed=seed, regularization=lam,
                    target_fit_pairs=0, queries=len(queries), gallery=len(gallery), **scores, **diag, **fitted.storage(),
                    fit_seconds=fit_time, projection_seconds=projection_time, retrieval_seconds=retrieval_time,
                    process_peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                ))
                if (size, dim) == PRIMARY:
                    successes = values[:, 0].reshape(-1, 5).sum(axis=1).astype(int)
                    predictions[method][seed] = successes / 5
                    for index, group in enumerate(successes):
                        groups.add(dict(method=method, seed=seed, gallery_image_ordinal=index,
                                        queries=5, hits_at_1=int(group)))
    return predictions


def decision(delta, lower, upper):
    if not all(np.isfinite([delta, lower, upper])) or lower > upper:
        return "INVALID"
    if delta >= .02 and lower > 0:
        return "PASS"
    if upper < .02:
        return "FAIL"
    return "INCONCLUSIVE"


def bootstrap(predictions, baseline, chance, repeats=5000):
    methods = {name: np.stack([by_seed[seed] for seed in SEEDS]) for name, by_seed in predictions.items()}
    count = methods["M3"].shape[1]
    draws = np.random.default_rng(15061).integers(count, size=(repeats, count))

    def contrast(left, right):
        paired = left - right
        per_image = paired.mean(axis=0)
        lo, hi = np.percentile(per_image[draws].mean(axis=1), (2.5, 97.5))
        return {"delta": float(per_image.mean()), "ci95": [float(lo), float(hi)],
                "by_seed": dict(zip(map(str, SEEDS), map(float, paired.mean(axis=1)), strict=True))}

    effect = contrast(methods["M3"], methods[baseline])
    shuffled = float(methods["M6"].mean())
    triggered = shuffled >= chance + .02 or shuffled >= float(methods["M3"].mean())
    means = {name: dict(mean=float(v.mean()), by_seed=dict(zip(map(str, SEEDS), map(float, v.mean(axis=1)), strict=True)))
             for name, v in methods.items()}
    return {"status": decision(effect["delta"], *effect["ci95"]), "locked_baseline": baseline,
            "primary": effect, "methods": means, "seed_set": SEEDS, "pairs": 256, "dimension": 32,
            "conditional_on": "fixed target gallery and fitted seed set", "bootstrap_draws": repeats,
            "bootstrap_seed": 15061, "clusters": count, "paired_chance": chance,
            "control": {"flagged": triggered, "shuffle_vs_paired": contrast(methods["M6"], methods["M3"]),
                        "shuffle_vs_analytic_chance": contrast(methods["M6"], chance),
                        "checks": "No fixed points, bijection, archived identity checks, source fold disjointness, and pre-COCO lock enforced.",
                        "interpretation": "Verified shuffle exceeded the registered diagnostic rule." if triggered
                        else "Shuffled CCA did not trigger the registered diagnostic."}}


def plots(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (output / "015a_metrics.csv").open(newline="") as stream:
        data = list(csv.DictReader(stream))
    names = {"M1": "PCA + Procrustes", "M2": "PCA + Ridge", "M3": "Regularized CCA",
             "M4": "PLS-SVD", "M5": "Random projection + Ridge", "M6": "Shuffled CCA"}
    for axis, fixed, file, xlabel in (
        ("dimension", ("pairs", 256), "dimensions", "Shared dimensionality"),
        ("pairs", ("dimension", 32), "data_efficiency", "Flickr8k training pairs"),
    ):
        fig, ax = plt.subplots(figsize=(7.5, 4.1), layout="constrained")
        for method in METHODS:
            selected = defaultdict(list)
            for row in data:
                if row["method"] == method and int(row[fixed[0]]) == fixed[1]:
                    selected[int(row[axis])].append(100 * float(row["recall_at_1"]))
            ordered = sorted((k, group) for k, group in selected.items() if len(group) == len(SEEDS))
            x = [k for k, _ in ordered]
            y = [np.mean(group) for _, group in ordered]
            ax.plot(x, y, "o-", label=names[method], linewidth=2.2 if method == "M3" else 1.2)
        ax.set(xlabel=xlabel, ylabel="COCO Recall@1 (%)", xscale="log", title="Flickr8k to COCO zero-shot retrieval")
        ticks = DIMS if axis == "dimension" else SIZES
        ax.set_xticks(ticks, labels=list(map(str, ticks)))
        ax.grid(True, alpha=.22)
        ax.legend(ncol=2, fontsize=8)
        fig.savefig(output / f"015a_{file}.png", dpi=160)
        plt.close(fig)


def cpu_description():
    cpu = Path("/proc/cpuinfo").read_text().splitlines()
    return next((line.split(":", 1)[1].strip() for line in cpu if line.startswith("model name")), platform.machine())


def experiment(args):
    output = args.output
    output.mkdir(parents=True)
    started = perf_counter()
    deadline = started + BUDGET
    parity = None
    evidence = {}
    times = {}
    skips = Log(output / "015a_skipped.csv", ["phase", "seed", "pairs", "dimension", "method", "fold",
                                            "regularization", "rank", "reason"])
    try:
        with threadpool_limits(1):
            transfer = run_path(str(ROOT / "experiments/008a_coco_transfer.py"))
            helpers = transfer["old"]
            tick = perf_counter()
            verify_inputs("006a", args.source_cache, evidence)
            index, arrays, _ = helpers["load_cache"](args.source_cache)
            source = arrays["minilm_text"][:4000], arrays["dinov2_image"][:800], np.array(
                [row["caption_classes"] for row in index[:800]])
            times["source_verification_seconds"] = perf_counter() - tick
            tick = perf_counter()
            baseline, choices = validation_lock(helpers, source, output, skips, deadline)
            times["validation_seconds"] = perf_counter() - tick
            print(f"Source-only lock written. Primary baseline: {baseline}", flush=True)
            tick = perf_counter()
            verify_inputs("008a", args.target_cache, evidence)
            target_index, vectors, _ = transfer["load_target"](args.target_cache)
            relevance = helpers["relevance"](np.array([row["caption_classes"] for row in target_index[256:]]))
            target = vectors["minilm_text"][1280:], vectors["dinov2_image"][256:], relevance
            times["target_verification_seconds"] = perf_counter() - tick
            tick = perf_counter()
            parity = historical_parity(transfer, source, target, output)
            times["parity_seconds"] = perf_counter() - tick
            print(f"EXP008A parity passed. Maximum difference: {parity['max_absolute_error']:.3g}", flush=True)
            tick = perf_counter()
            predictions = evaluate(helpers, source, target, choices, output, skips, deadline)
            times["candidate_evaluation_seconds"] = perf_counter() - tick
            chance = float(relevance.sum(axis=1).mean() / relevance.shape[1])
            screen = bootstrap(predictions, baseline, chance)
            screen["historical_parity"] = parity
            plots(output)
    except (Exception, KeyboardInterrupt) as error:
        status = "INTERRUPTED" if isinstance(error, (BudgetExceeded, KeyboardInterrupt)) else "INVALID"
        write_json(output / "015a_screen.json",
                   {"status": status, "error": str(error), "historical_parity": parity})
        raise
    else:
        write_json(output / "015a_screen.json", screen)
        print(f"Primary decision: {screen['status']}", flush=True)
    finally:
        write_json(output / "015a_inputs.json", evidence)
        write_json(output / "015a_environment.json", {
            "starting_git_revision": BASE, "protocol_commit": PROTOCOL,
            "execution_git_revision": git("rev-parse", "HEAD").decode().strip(),
            "python": platform.python_version(), "platform": platform.platform(), "cpu": cpu_description(),
            "visible_cpu_count": os.cpu_count(),
            "packages": {name: version(name) for name in ("numpy", "scipy", "matplotlib", "threadpoolctl", "torch")},
            "blas": threadpool_info(), "effective_blas_threads_during_experiment": 1, "device": "CPU",
            "cache_only_no_encoders": True, "source_cache_argument": str(args.source_cache),
            "target_cache_argument": str(args.target_cache), "command": list(os.sys.argv),
            "phase_seconds": times, "runtime_seconds": perf_counter() - started,
            "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
            "peak_scope": "Linux process high-water RSS, including cache validation and imports; per-condition values are cumulative",
        })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--target-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    experiment(parser.parse_args())
