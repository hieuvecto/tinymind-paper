"""Offline training-only auxiliary CLIP alignment for EXP013A."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import platform
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
import subprocess
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BASE = "revision-withheld"
PROTOCOL = "revision-withheld"
A = run_path(str(ROOT / "experiments/015a_shared_latent_subspace.py"))
H = run_path(str(ROOT / "experiments/006a_flickr8k_alignment.py"))
DIM, TOL = 32, 1e-12
SEEDS = A["SEEDS"]
VIEWS = ("minilm_text", "dinov2_image", "clip_image")
KEYS = ("x_mean", "y_mean", "x_projection", "y_projection")
METHODS = ("M4", "without_Z", "collective", "shuffled_Z")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def pinned(path):
    data = git("show", f"{BASE}:{path}")
    if (ROOT / path).read_bytes() != data:
        raise ValueError(f"Historical file differs from the pinned tree: {path}")
    return data


def load_cache(domain, path, fingerprints):
    fits = domain == "006a"
    wanted = VIEWS if fits else VIEWS[:2]
    ledger = dict((name, digest) for digest, name in
                  (line.split("  ", 1) for line in pinned(f"manifests/{domain}_SHA256SUMS").decode().splitlines()))
    meta_name, index_name = f"{domain}_cache_manifest.json", f"{domain}_index.json"
    for name in (meta_name, index_name, *(f"{view}.npy" for view in wanted)):
        if not (path / name).is_file():
            raise FileNotFoundError(f"Required {domain} cache artifact missing: {path / name}")
        expected = ledger[f"cache/{domain}/{name}"]
        if H["file_hash"](path / name) != expected:
            raise ValueError(f"Cache fingerprint mismatch: {domain}/{name}")
        fingerprints[f"{domain}/{name}"] = {"sha256": expected, "bytes": (path / name).stat().st_size}
    index = H["read_json"](path / index_name)
    manifest = H["read_json"](path / meta_name)
    idx_hash = fingerprints[f"{domain}/{index_name}"]["sha256"]
    if manifest["index_sha256"] != idx_hash:
        raise ValueError("Cache manifest index mismatch")
    splits = H["SPLITS"] if fits else ("train",) * 256 + ("val",) * 200
    ids = ("source_id_sha256", "decoded_rgb_sha256") if fits else (
        "coco_image_id", "flickr_photo_id", "decoded_rgb_sha256")
    if tuple(row["split"] for row in index) != splits:
        raise ValueError("Unexpected historical split or row order")
    if any(len({row[key] for row in index}) != len(index) for key in ids):
        raise ValueError("Duplicate archived image identity")
    if any(len(row["caption_classes"]) != 5 for row in index):
        raise ValueError("Invalid historical caption grouping")
    membership = {}
    if any(membership.setdefault(c, row["split"]) != row["split"]
           for row in index for c in row["caption_classes"]):
        raise ValueError("Archived caption class crosses splits")
    model = pinned("manifests/006a_model_manifest.json")
    dataset_path = "manifests/006a_dataset_manifest.json" if fits else "manifests/008a_dataset.json"
    ds_bytes = pinned(dataset_path)
    dataset = H["read_json"](ROOT / dataset_path)
    model_sha, ds_sha = sha256(model).hexdigest(), sha256(ds_bytes).hexdigest()
    if fits:
        if (dataset["image_and_caption_index_sha256"] != idx_hash
                or manifest["model_manifest_sha256"] != model_sha
                or manifest["dataset_manifest_sha256"] != ds_sha):
            raise ValueError("EXP006A source provenance mismatch")
    else:
        if (dataset["index_sha256"] != idx_hash or manifest["dataset_manifest_sha256"] != ds_sha
                or manifest["historical_model_manifest_sha256"] != model_sha):
            raise ValueError("EXP008A target provenance mismatch")
        all_captions = [i for row in index for i in row["caption_ids"]]
        if len(all_captions) != 5 * len(index) or len(set(all_captions)) != len(all_captions):
            raise ValueError("Unexpected official COCO caption uniqueness")
        for group in (index[:256], index[256:]):
            order = [row["coco_image_id"] for row in group]
            if order != sorted(order) or any(row["caption_ids"] != sorted(row["caption_ids"]) for row in group):
                raise ValueError("Unexpected official ordering")
    fingerprints[dataset_path] = {"sha256": ds_sha}
    fingerprints["manifests/006a_model_manifest.json"] = {"sha256": model_sha}
    data = []
    for name in wanted:
        file = path / f"{name}.npy"
        spec = manifest["arrays"][name]
        value = np.load(file, mmap_mode="r", allow_pickle=False)
        is_text = name == "minilm_text"
        shape = (len(index) * (5 if is_text else 1), 512 if name == "clip_image" else 384)
        if (value.shape != shape or value.dtype != np.float32 or list(shape) != spec["shape"]
                or spec["index_sha256"] != idx_hash or spec["sha256"] != fingerprints[f"{domain}/{file.name}"]["sha256"]
                or spec["bytes"] != file.stat().st_size or spec["path"] != file.name):
            raise ValueError(f"Array metadata inconsistent: {domain}/{name}")
        sliced = value[:4000:5] if fits and is_text else value[:800] if fits else value[1280:] if is_text else value[256:]
        if not np.isfinite(sliced).all() or np.any(np.linalg.norm(sliced, axis=1) == 0):
            raise ValueError(f"Invalid score inputs: {domain}/{name}")
        data.append(sliced.astype(np.float64))
    return tuple(data), None if fits else H["relevance"](np.array([row["caption_classes"] for row in index[256:]]))


def collective_fit(views, dimension):
    widths = [v.shape[1] for v in views]
    cuts = np.cumsum([0, *widths])
    slices = [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    means = [v.mean(axis=0) for v in views]
    centered = [v - m for v, m in zip(views, means, strict=True)]
    if len({len(v) for v in views}) != 1 or len(views[0]) < 2 or not 0 < dimension <= cuts[-1]:
        raise ValueError("Invalid collective fit shapes")
    size = int(cuts[-1])
    joint = np.zeros((size, size), dtype=np.float64)
    norms = []
    for i, left in enumerate(centered):
        for j in range(i+1, len(centered)):
            cross = left.T @ centered[j] / (len(left)-1)
            norm = float(np.linalg.norm(cross))
            if norm <= 0 or not np.isfinite(norm):
                raise ValueError("Zero or nonfinite covariance block")
            normalized = cross / norm
            joint[slices[i], slices[j]] = normalized
            joint[slices[j], slices[i]] = normalized.T
            norms.append(norm)
    eigen, vectors = eigh(joint, subset_by_index=[size-dimension, size-1])
    if not np.isfinite(eigen).all() or eigen[0] <= size * np.finfo(float).eps * max(1., abs(eigen[-1])):
        raise ValueError("Insufficient positive numerical rank")
    blocks = [vectors[s, ::-1].copy() for s in slices]
    return tuple(means), tuple(blocks), dict(block_frobenius_norms=norms, minimum_retained_eigenvalue=float(eigen[0]),
                                           maximum_retained_eigenvalue=float(eigen[-1]))


def two_view(means, blocks):
    return dict(zip(KEYS, (*means[:2], *blocks[:2]), strict=True))


def project(model, query, gallery):
    x = (query - model["x_mean"]) @ model["x_projection"]
    y = (gallery - model["y_mean"]) @ model["y_projection"]
    return x, y


def stable_scores(x, y):
    result = A["unit"](x) @ A["unit"](y).T
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite retrieval scores")
    return result


def score_agreement(reference, actual):
    error = float(np.max(np.abs(reference-actual)))
    rank_reference, rank_actual = H["rank_scores"](reference), H["rank_scores"](actual)
    differing = np.any(rank_reference != rank_actual, axis=1)
    inversions = 0
    for scores, ranking in zip(reference[differing], rank_actual[differing], strict=True):
        in_order = scores[ranking]
        inversions += int(np.count_nonzero(np.triu(in_order[None, :] - in_order[:, None] > TOL, 1)))
    return dict(max_abs_score_delta=error, queries_with_rank_differences=int(differing.sum()),
                material_inversions=inversions, passed=error <= TOL and not inversions)


def drop_auxiliary(model):
    with BytesIO() as stream:
        np.savez(stream, **{key: model[key] for key in KEYS})
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            if set(archive.files) != set(KEYS):
                raise ValueError("Inference contains non-X/Y data")
            return {key: archive[key] for key in KEYS}


def shuffle_order(order, seed):
    n = len(order)
    if len(np.unique(order)) != n:
        raise ValueError("Cannot derange repeated original image identities")
    if n == 800:
        original = A["shuffled_indices"](np.random.default_rng([131021, 60611, 800]), n)
        partners = np.argsort(order)[original[order]]
    else:
        partners = A["shuffled_indices"](np.random.default_rng([131021, seed, 256]), n)
    if not np.array_equal(np.sort(partners), np.arange(n)) or np.any(partners == np.arange(n)):
        raise ValueError("Invalid Z-only derangement")
    return partners


def summarize(scores, relevance):
    vals, first = H["query_metrics"](H["rank_scores"](scores), relevance)
    metrics = dict(zip(A["METRICS"], (*map(float, vals.mean(0)), float(np.median(first))), strict=True))
    return metrics, vals[:, 0].reshape(-1, 5).sum(1).astype(int)


def size_bytes(arrays):
    return sum(a.nbytes for a in arrays)


def archived_metrics():
    raw = pinned("results/015a_metrics.csv")
    rows = {(int(row["pairs"]), int(row["seed"])): row for row in csv.DictReader(raw.decode().splitlines())
            if row["method"] == "M4" and int(row["pairs"]) in (256, 800) and row["dimension"] == "32"}
    if set(rows) != {(n, s) for n in (256, 800) for s in SEEDS}:
        raise ValueError("Missing archived EXP015A parity conditions")
    return rows, sha256(raw).hexdigest()


def inference(groups, repeats=10000):
    if any(set(by_seed) != set(SEEDS) for by_seed in groups.values()):
        raise ValueError("Missing primary seeds")
    draw = np.random.default_rng(131031).integers(200, size=(repeats, 200))
    def contrast(left, right):
        a, b = groups[left], groups[right]
        diff = np.stack([a[s] - b[s] for s in SEEDS])
        per_image = diff.sum(axis=0) / (len(SEEDS)*5)
        lo, hi = np.percentile(per_image[draw].mean(1), [2.5,97.5])
        return dict(delta=float(diff.sum() / (len(SEEDS)*200*5)),
                    ci95=[float(lo), float(hi)],
                    by_seed={str(s): float(diff[i].sum()/1000) for i,s in enumerate(SEEDS)})
    main = contrast("collective", "M4")
    paired = contrast("collective", "shuffled_Z")
    status = A["decision"](main["delta"], *main["ci95"])
    return dict(status=status, primary=main, aligned_minus_shuffled=paired,
                attribution_supported=status == "PASS" and paired["ci95"][0] > 0,
                mean_r1={k: float(sum(v.sum() for v in by_seed.values()) / 3000) for k, by_seed in groups.items()},
                bootstrap_draws=repeats, bootstrap_seed=131031, cluster_count=200,
                conditioning="fixed reused COCO gallery and fixed Flickr8k seed fits")


def experiment(args):
    args.output.mkdir(parents=True)
    output = args.output
    started = perf_counter()
    fingerprints, times = {}, {}
    results = A["Log"](output / "013a_metrics.csv")
    parity = A["Log"](output / "013a_parity.csv")
    groups_log = A["Log"](output / "013a_groups.csv")
    controls = []
    primary = {method: {} for method in METHODS}
    baseline_scores = {}
    scores_800 = {}
    try:
        with threadpool_limits(1):
            actual_threads = threadpool_info()
            t = perf_counter()
            source, _ = load_cache("006a", args.source_cache, fingerprints)
            target, relevance = load_cache("008a", args.target_cache, fingerprints)
            reference, reference_digest = archived_metrics()
            fingerprints["results/015a_metrics.csv"] = {"sha256": reference_digest}
            times["cache_verification_seconds"] = perf_counter()-t
            max_parity = 0.

            def record(method, n, seed, scores, summary, counts, **cost):
                results.add(dict(method=method, pairs=n, dimension=DIM, seed=seed, target_fit_pairs=0,
                                 interpretation="primary" if n == 256 else "secondary representative"
                                 if seed == SEEDS[0] else "secondary order check", **summary, **cost,
                                 process_peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss))
                if n == 256:
                    primary[method][seed] = counts
                    for ordinal, hits in enumerate(counts):
                        groups_log.add(dict(method=method, seed=seed, image_ordinal=ordinal, hits_at_1=int(hits)))
                elif seed == SEEDS[0]:
                    scores_800[method] = scores
                else:
                    agreement = score_agreement(scores_800[method], scores)
                    controls.append(dict(control="full_set_order", method=method, pairs=n, seed=seed, **agreement))
                    if not agreement["passed"]:
                        raise ValueError("Full-set permutation consistency failed")

            for n in (256, 800):
                for seed in SEEDS:
                    order = A["training_order"](seed, n)
                    x,y = (v[order] for v in source[:2])
                    t = perf_counter()
                    model, _ = A["fit"]("M4", A["view"](x), A["view"](y), x, y, seed, n, DIM, 3, None)
                    fit_time = perf_counter()-t
                    t = perf_counter()
                    projected = model.project(*target)
                    projection_time = perf_counter()-t
                    t = perf_counter()
                    scores = stable_scores(*projected)
                    metrics, counts = summarize(scores, relevance)
                    score_time = perf_counter()-t
                    baseline_scores[n,seed] = scores
                    for key, value in metrics.items():
                        old = float(reference[n,seed][key])
                        error = abs(value-old)
                        max_parity = max(max_parity, error)
                        parity.add(dict(pairs=n, seed=seed, metric=key, expected=old, measured=value, error=error))
                    bytes_ = model.storage()["fitted_bytes"]
                    record("M4", n, seed, scores, metrics, counts, fit_seconds=fit_time,
                           projection_seconds=projection_time, retrieval_seconds=score_time,
                           inference_fitted_bytes=bytes_, retained_fit_bytes=bytes_, deployed_parameters=bytes_//8)
            if max_parity > TOL:
                raise ValueError(f"Historical M4 parity failed with error {max_parity}")
            print(f"Historical M4 parity matched 36 endpoints; max error {max_parity:.3g}", flush=True)

            for method in METHODS[1:]:
                for n in (256,800):
                    for seed in SEEDS:
                        order = A["training_order"](seed,n)
                        indices = order[shuffle_order(order, seed)] if method == "shuffled_Z" else order
                        train = tuple(v[order if i < 2 else indices] for i,v in enumerate(source))
                        if method == "without_Z":
                            train = train[:2]
                        t = perf_counter()
                        means, blocks, diag = collective_fit(train, DIM)
                        total_bytes = size_bytes((*means,*blocks))
                        reduced = two_view(means, blocks)
                        fit_time = perf_counter()-t
                        t = perf_counter()
                        projected = project(reduced,*target)
                        projection_time = perf_counter()-t
                        t = perf_counter()
                        before = stable_scores(*projected)
                        stats, counts = summarize(before, relevance)
                        score_time = perf_counter()-t
                        if method == "without_Z":
                            agreement = score_agreement(baseline_scores[n,seed], before)
                            controls.append(dict(control="without_Z_vs_M4", pairs=n, seed=seed, **agreement))
                            if not agreement["passed"]:
                                raise ValueError("Two-view equivalence failed")
                        else:
                            after = stable_scores(*project(drop_auxiliary(reduced),*target))
                            exact = bool(np.array_equal(H["rank_scores"](before), H["rank_scores"](after)))
                            controls.append(dict(control="Z_deletion", method=method,pairs=n,seed=seed,
                                                 max_absolute_delta=float(np.max(np.abs(before-after))), exact_ranks=exact,
                                                 auxiliary_permutation_sha256=A["fingerprint"](indices) if method == "shuffled_Z" else None,
                                                 auxiliary_fixed_points=int(np.sum(indices==order)) if method == "shuffled_Z" else None,
                                                 **diag))
                            if not exact:
                                raise ValueError("Removing Z changed inference ranks")
                        fitted_bytes = size_bytes(reduced.values())
                        record(method,n,seed,before,stats,counts,fit_seconds=fit_time,
                               projection_seconds=projection_time,retrieval_seconds=score_time,
                               inference_fitted_bytes=fitted_bytes,retained_fit_bytes=total_bytes,
                               deployed_parameters=fitted_bytes//8)
            screen = inference(primary)
            screen["historical_parity"] = dict(rows=36, max_absolute_error=max_parity, tolerance=TOL, status="PASS")
            print(f"Primary decision: {screen['status']}", flush=True)
    except Exception as error:
        A["write_json"](output / "013a_screen.json", dict(status="INVALID", reason=str(error)))
        raise
    else:
        A["write_json"](output / "013a_screen.json", screen)
    finally:
        A["write_json"](output / "013a_controls.json", controls)
        A["write_json"](output / "013a_inputs.json", fingerprints)
        usage=getrusage(RUSAGE_SELF)
        A["write_json"](output / "013a_environment.json", dict(
            base=BASE, protocol=PROTOCOL, implementation=git("rev-parse","HEAD").decode().strip(),
            python=platform.python_version(), platform=platform.platform(), cpu=A["cpu_description"](),
            versions={p:version(p) for p in ("numpy","scipy","threadpoolctl")},
            threadpools=actual_threads, wall_seconds=perf_counter()-started, cpu_seconds=usage.ru_utime+usage.ru_stime,
            peak_rss_kib=usage.ru_maxrss, **times,
        ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("source-cache","target-cache","output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    experiment(parser.parse_args())
