"""Preregistered EXP016D matched MobileNetV3-Small versus Large comparison."""
from argparse import ArgumentParser
from contextlib import ExitStack
import csv
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
C = run_path(str(ROOT / "experiments/016c_ridge_scaling.py"))
A, L, H, W = (C[key] for key in ("A", "L", "H", "W"))
WORKER = run_path(str(ROOT / "experiments/016d_image_worker.py"))
BASE = "revision-withheld"
DRAWS, OLD, N, OUT = C["SEEDS"], C["R0"], 3200, "016d_"
ORDER = (("T", "Small", "Large"), ("Small", "Large", "T"), ("Large", "T", "Small"))


def archive(name):
    data = L["git"]("show", f"{BASE}:results/016c_{name}")
    if (ROOT / f"results/016c_{name}").read_bytes() != data:
        raise ValueError(f"Archived EXP016C artefact changed: {name}")
    return data


def load_cache(directory, ledger):
    prior = json.loads(archive("cost.json"))["private_cache_arrays"]
    if len(ledger["selected"]) != json.loads(archive("selection.json"))["selected_unique_additions"]:
        raise ValueError("Historical cache row count differs from the ledger")
    arrays = {}
    for name, expected in prior.items():
        file = directory / f"{name}_additions.npy"
        if file.stat().st_size != expected["bytes"] or H["file_hash"](file) != expected["sha256"]:
            raise ValueError(f"EXP016C {name} cache fingerprint mismatch")
        values = np.load(file, allow_pickle=False, mmap_mode="r")
        if values.dtype != np.float32 or list(values.shape) != expected["shape"] or not np.isfinite(values).all():
            raise ValueError(f"Invalid EXP016C {name} cache array")
        arrays[name] = values
    return arrays, prior


def cohort(ledger, names, seed):
    mapped = {name: index for index, name in enumerate(names)}
    exact = ledger["orders"][str(seed)][:N-800]
    if len(set(exact)) != N-800:
        raise ValueError("EXP016C cohort membership is incomplete or repeated")
    return [mapped[name] for name in exact]


def parity(key, ranking, positives, archived_metrics, archived_groups):
    metrics, hits = L["summarize"](ranking, positives)
    reference = archived_metrics[key]
    match = A["A"]["fingerprint"](ranking) == reference["ranking_sha256"]
    groups = np.array_equal(hits, archived_groups[key])
    arm, draw = key
    return [{"arm": arm, "draw": draw, "metric": name, "archived": float(reference[name]),
             "observed": value, "absolute_error": abs(value-float(reference[name])),
             "groups_match": groups, "ranking_sha256_match": match} for name, value in metrics.items()]


def passed_parity(parities):
    return len(parities) == (1+2*len(DRAWS))*6 and all(
        np.isfinite(row["absolute_error"]) and row["absolute_error"] <= 1e-12 and row["groups_match"]
        and row["ranking_sha256_match"] for row in parities)


def prepare(args, out):
    if args.selection_summary.read_bytes() != archive("selection.json"):
        raise ValueError("The selection summary differs from archived EXP016C")
    source, target, source_paths, gallery_paths, positives, ledger, evidence = C["inputs"](args)
    arrays, cache_meta = load_cache(args.feature_cache, ledger)
    if args.large.stat().st_size != 22139423 or H["file_hash"](args.large) != WORKER["LARGE_HASH"]:
        raise ValueError("Large checkpoint size or digest differs")
    evidence.update({"large_checkpoint": {"sha256": WORKER["LARGE_HASH"], "bytes": args.large.stat().st_size,
                    "weight_spec": "torchvision MobileNet_V3_Large_Weights.IMAGENET1K_V1"},
                     "exp016c_feature_cache": cache_meta,
                     "exp016c_archive_hashes": {name: sha256(archive(name)).hexdigest()
                         for name in ("metrics.csv", "groups.csv", "selection.json", "cost.json", "shuffled.json")}})
    A["write_json"](out / (OUT+"inputs.json"), evidence)
    return source, target, source_paths, gallery_paths, positives, ledger, arrays


def fitting_inputs(source, target, paths, ledger, arrays):
    ids = A["A"]["training_order"](OLD, 800)
    source_text, source_image = (values[ids] for values in source)
    jpegs = [paths[i] for i in ids]
    teacher = A["m4"](source_text, source_image)
    q, y = teacher.project(*target)
    _, original_y = teacher.project(source_text, source_image)
    names = sorted(ledger["selected"])
    added_image = arrays["dinov2"].astype(np.float64)
    return teacher, q, y, jpegs, names, source_text, A["unit"](original_y), A["unit"](
        (added_image-teacher.y_mean) @ teacher.y_projection)


def fits(arm, source_pool, added_pool, gallery_pool, source_text, added_text, target_text,
         original_y, added_y, q, subsets, shuffle_reference=None):
    ranks, heads, costs, controls = {}, {}, [], []
    for draw, (cache_ids, pool_ids) in subsets.items():
        train = C["prefix_features"](source_pool, added_pool, pool_ids)
        targets = C["prefix_features"](original_y, added_y, cache_ids)
        tick = perf_counter()
        head = A["ridge"](train, targets, 4)
        costs.append({"arm": arm, "draw": draw, "fit_seconds": perf_counter()-tick,
                      "caption_pairs": 0, "incremental_caption_pairs": 0, "head_bytes": sum(v.nbytes for v in head)})
        ranks[arm, draw] = A["rank"](q, A["apply_head"](gallery_pool, head))
        heads[arm, draw] = head
        tick = perf_counter()
        direct = A["m4"](C["prefix_features"](source_text, added_text, cache_ids), train)
        costs.append({"arm": f"{arm}_D", "draw": draw, "fit_seconds": perf_counter()-tick,
                      "caption_pairs": N, "incremental_caption_pairs": N-800,
                      "head_bytes": direct.y_mean.nbytes+direct.y_projection.nbytes})
        dq, dy = direct.project(target_text, gallery_pool)
        ranks[f"{arm}_D", draw] = A["rank"](dq, dy)
        if shuffle_reference is None:
            continue
        shuffled, order = C["shuffle_added"](targets, draw, N)
        digest = A["A"]["fingerprint"](order)
        if digest != shuffle_reference[draw] or not np.array_equal(targets[:800], shuffled[:800]) or np.any(order == np.arange(len(order))):
            raise ValueError("Added-only shuffle no longer matches historical control")
        tick = perf_counter()
        head = A["ridge"](train, shuffled, 4)
        costs.append({"arm": "Large_SHUFFLED", "draw": draw, "fit_seconds": perf_counter()-tick,
                      "caption_pairs": 0, "incremental_caption_pairs": 0, "head_bytes": sum(v.nbytes for v in head)})
        ranks["Large_SHUFFLED", draw] = A["rank"](q, A["apply_head"](gallery_pool, head))
        controls.append({"draw": draw, "fixed_prefix": 800, "shuffled_additions": len(order),
                         "added_fixed_points": int(np.sum(order == np.arange(len(order)))), "sha256": digest})
    return ranks, heads, costs, controls


def replay_parity(out, ranks, positives):
    labels = {"Small": "S", "Small_D": "D", "T": "T"}
    metrics = {(row["arm"], int(row["draw"])): row
               for row in csv.DictReader(archive("metrics.csv").decode().splitlines())
               if int(row["pairs"]) == N or row["arm"] == "T"}
    counts = {key: [] for key in metrics}
    for row in csv.DictReader(archive("groups.csv").decode().splitlines()):
        key = row["arm"], int(row["draw"])
        if int(row["pairs"]) == N or row["arm"] == "T":
            if int(row["image_ordinal"]) != len(counts[key]):
                raise ValueError("Archived grouped order differs")
            counts[key].append(int(row["hits_at_1"]))
    results = [r for (arm, seed), ranking in ranks.items()
               for r in parity((labels[arm], seed), ranking, positives, metrics, counts)]
    A["write_rows"](out / (OUT+"parity.csv"), results)
    if not passed_parity(results):
        raise ValueError("EXP016C parity failed")
    print("EXP016C parity: 42 metrics, 1,400 grouped counts and seven ranking hashes matched", flush=True)


def boot(groups):
    draws = np.random.Generator(np.random.PCG64(61604)).integers(0, 200, size=(10000, 200))
    comparisons = {}
    for arm in ("Small", "T", "Large_D", "Large_SHUFFLED"):
        delta = np.array([groups["Large", draw] - groups[arm, OLD if arm == "T" else draw]
                          for draw in DRAWS])/5
        clusters = delta.mean(axis=0)
        comparisons[f"Large_minus_{arm}"] = {"delta": float(clusters.mean()),
            "ci95": np.percentile(clusters[draws].mean(axis=1), [2.5, 97.5]).tolist(),
            "per_draw_delta": dict(zip(map(str, DRAWS), map(float, delta.mean(axis=1)), strict=True))}
    return comparisons


def primary_decision(value, low, high):
    if value >= .02 and low > 0:
        return "PASS"
    return "FAIL" if high < .02 else "INCONCLUSIVE"


def quality_decision(low, high):
    if low > -.02:
        return "PASS"
    return "FAIL" if high < -.02 else "INCONCLUSIVE"


def cost_decision(median_speedup, size_ratio):
    return "PASS" if median_speedup >= 5 and size_ratio <= .25 else "FAIL"


def child(stack, config):
    path = ROOT / "experiments/016d_image_worker.py"
    prior = ROOT / "experiments/016a_image_worker.py"
    offline = ROOT / "scripts/006a_offline.py"
    cmd = [sys.executable, str(offline), str(path)]
    if config["arm"] != "T":
        config["parent_mount_namespace"] = os.readlink("/proc/self/ns/mnt")
        packages = [Path(p).resolve() for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        cmd = A["isolated_command"](cmd, [sys.prefix, *packages], [
            offline, path, prior, Path(config["checkpoint"]), Path(config["head"]), *map(Path, config["images"])
        ])
    proc = subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    stack.callback(A["stop_child"], proc)
    return proc, A["request"](proc, json.dumps(config))


def benchmark(args, images, teacher, q, y, heads, ranks):
    out = args.private
    pieces = {"Small": args.mobile, "Large": args.large, "T": args.dino}
    teacher_gallery = out / "teacher_gallery.npy"
    np.save(teacher_gallery, y, allow_pickle=False)
    probes = {"dinov2_weights": str(args.dino / "model.safetensors"),
              "source_dinov2_cache": str(args.source_cache / "dinov2_image.npy"),
              "coco_dinov2_cache": str(args.target_cache / "dinov2_image.npy"),
              "incremental_dinov2_cache": str(args.feature_cache / "dinov2_additions.npy"),
              "teacher_gallery": str(teacher_gallery)}
    if not all(Path(target).is_file() for target in probes.values()):
        raise ValueError("An isolation probe has no live parent file")
    measurements, verified, costs = [], {}, {}
    for draw in DRAWS:
        with ExitStack() as stack:
            workers, warm = {}, {}
            for arm in ORDER[0] if draw == DRAWS[0] else ("Small", "Large"):
                head = out / f"{arm}_{draw}.npz"
                params = (teacher.y_mean, teacher.y_projection, np.zeros(32)) if arm == "T" else heads[arm,draw]
                A["private_head"](head, params)
                worker, detail = child(stack, {"arm": arm, "images": list(map(str, images)),
                        "checkpoint": str(pieces[arm]), "head": str(head), "probes": probes if arm != "T" else {}})
                workers[arm] = worker
                if draw == DRAWS[0]:
                    costs[arm] = detail
                reply = A["request"](worker, "warmup")
                warm[arm] = np.array(reply["vectors"], dtype=np.float64)
                if arm != "T":
                    expected = ranks[arm, draw]
                    scores = A["rank"](q, warm[arm])
                    if not np.array_equal(scores, expected):
                        raise ValueError(f"Isolated ingestion ranking mismatch: {arm}, {draw}")
                    verified[f"{arm}_{draw}"] = {"ranking_sha256": A["A"]["fingerprint"](scores),
                                                "identical": True, "isolation": detail["isolation"]}
            if draw != DRAWS[0]:
                continue
            for number, order in enumerate(ORDER, 1):
                for slot, arm in enumerate(order, 1):
                    res = A["request"](workers[arm], "pass")
                    if not np.array_equal(np.asarray(res["vectors"], dtype=np.float64), warm[arm]):
                        raise ValueError("Gallery changed between timing passes")
                    wall = res["seconds"]
                    if len(wall) != len(images) or not all(np.isfinite(t) and t > 0 for t in wall):
                        raise ValueError("Invalid timing frame")
                    costs[arm]["peak_rss_kib"] = res["peak_rss_kib"]
                    measurements.extend({"arm": arm, "pass": number, "slot": slot, "image_ordinal": i, "seconds": t}
                                        for i, t in enumerate(wall))
                    print(f"Timing {arm} pass {number} complete", flush=True)
    for arm, details in costs.items():
        latencies = [x["seconds"] for x in measurements if x["arm"] == arm]
        details["p50_seconds"], details["p95_seconds"] = np.percentile(latencies, [50, 95]).tolist()
    return costs, measurements, verified


def run(args):
    args.output.mkdir(parents=True)
    args.private.mkdir(parents=True, mode=0o700)
    out = args.output
    started, cpu = perf_counter(), process_time()
    stage = "inputs"
    write = A["write_json"]
    try:
        source, target, sp, gp, positives, ledger, arrays = prepare(args, out)
        print("Verified EXP016C ledger, exact nested cohorts, cached features and both checkpoints", flush=True)
        stage = "small_and_teacher_parity"
        torch = W["torch_cpu"]()
        teacher, q, y, source_jpegs, names, source_text, original_y, added_y = fitting_inputs(source, target, sp, ledger, arrays)
        tick = perf_counter()
        _, small, _ = W["mobile"](args.mobile)
        source_small, gallery_small = (C["mobile_features"](small, files, torch) for files in (source_jpegs, gp))
        small_seconds = perf_counter()-tick
        subsets = {seed: cohort(ledger, names, seed) for seed in DRAWS}
        small_ranks, small_heads, small_fit, _ = fits("Small", source_small, arrays["mobilenet"], gallery_small,
                     source_text, arrays["minilm"], target[0], original_y, added_y, q,
                     {seed: (ids, ids) for seed, ids in subsets.items()})
        small_ranks["T", OLD] = A["rank"](q, y)
        replay_parity(out, small_ranks, positives)
        stage = "large_encoding_and_fits"
        tick = perf_counter()
        _, large, _ = WORKER["large"](args.large)
        union = sorted(set().union(*map(set, subsets.values())))
        lookup = {original: i for i, original in enumerate(union)}
        additions = [Path(ledger["selected"][names[idx]]["path"]) for idx in union]
        source_large, gallery_large, added_large = (C["mobile_features"](large, files, torch)
                                                     for files in (source_jpegs, gp, additions))
        large_seconds = perf_counter()-tick
        if (source_large.shape[1], source_small.shape[1]) != (960, 576):
            raise ValueError("MobileNet pooled feature sizes differ from protocol")
        feature_file = args.private / "large_additions.npy"
        np.save(feature_file, added_large.astype(np.float32), allow_pickle=False)
        print(f"Encoded Large features for 800 original, {len(union)} unique additional and 200 gallery images", flush=True)
        references = {r["seed"]: r["permutation_sha256"] for r in json.loads(archive("shuffled.json")) if r["pairs"] == N}
        large_ranks, large_heads, large_fit, controls = fits("Large", source_large, added_large, gallery_large,
                     source_text, arrays["minilm"], target[0], original_y, added_y, q,
                     {seed: (ids, [lookup[idx] for idx in ids]) for seed, ids in subsets.items()}, references)
        ranks = {**small_ranks, **large_ranks}
        heads = {**small_heads, **large_heads}
        stage = "evaluation"
        metrics, grouped, groups = [], [], {}
        for (arm, draw), ranking in sorted(ranks.items()):
            stats, counts = L["summarize"](ranking, positives)
            key = {"arm": arm, "draw": draw, "pairs": 800 if arm == "T" else N, "target_fit_pairs": 0}
            metrics.append({**key, **stats, "ranking_sha256": A["A"]["fingerprint"](ranking)})
            grouped.extend({**key, "image_ordinal": i, "hits_at_1": int(n)} for i, n in enumerate(counts))
            groups[arm, draw] = counts
        A["write_rows"](out / (OUT+"metrics.csv"), metrics)
        A["write_rows"](out / (OUT+"groups.csv"), grouped)
        A["write_rows"](out / (OUT+"fit_cost.csv"), small_fit+large_fit)
        write(out / (OUT+"controls.json"), controls)
        comparisons = boot(groups)
        p = comparisons["Large_minus_Small"]
        screen = {"primary": primary_decision(p["delta"], *p["ci95"]),
                  "quality": quality_decision(*comparisons["Large_minus_T"]["ci95"]),
                  "contrasts": comparisons, "bootstrap_draws": 10000, "bootstrap_seed": 61604,
                  "cost": "UNEVALUATED", "replacement_candidate": False}
        write(out / (OUT+"screen.json"), screen)
        stage = "balanced_benchmark_and_isolation"
        costs, measurements, verified = benchmark(args, gp, teacher, q, y, heads, ranks)
        speed = costs["T"]["p50_seconds"] / costs["Large"]["p50_seconds"]
        size = costs["Large"]["deployment_bytes"] / costs["T"]["deployment_bytes"]
        cost = cost_decision(speed, size)
        screen.update({"cost": cost, "large_speedup": speed, "large_deployment_ratio": size,
                       "speed_pass": speed >= 5., "size_pass": size <= .25,
                       "replacement_candidate": screen["quality"] == cost == "PASS",
                       "isolation": verified})
        write(out / (OUT+"screen.json"), screen)
        write(out / (OUT+"cost.json"), {"workers": costs, "benchmark_draw": DRAWS[0], "balanced_order": ORDER,
              "small_load_and_encode_seconds": small_seconds, "large_load_and_encode_seconds": large_seconds,
              "unique_additions_encoded_for_large": len(union), "large_cache_bytes": feature_file.stat().st_size,
              "large_cache_sha256": H["file_hash"](feature_file),
              "common_text_projection_bytes": teacher.x_mean.nbytes + teacher.x_projection.nbytes,
              "incremental_teacher_encodes": 0, "incremental_minilm_encodes": 0})
        A["write_rows"](out / (OUT+"image_timings.csv"), measurements)
        print(f"Primary {screen['primary']}; quality {screen['quality']}; cost {cost}", flush=True)
    except Exception as exc:
        write(out / (OUT+"failure.json"), {"status": "BLOCKED" if isinstance(exc, FileNotFoundError) else "INVALID",
                                          "stage": stage, "error": type(exc).__name__})
        raise
    finally:
        write(out / (OUT+"environment.json"), {"base": BASE,
           "protocol": L["git"]("log", "-1", "--format=%H", "--", "protocols/016d_mobilenet_backbone_swap.md").decode().strip(),
           "implementation": L["git"]("rev-parse", "HEAD").decode().strip(), "python": platform.python_version(),
           "system": platform.platform(), "cpu": A["A"]["cpu_description"](), "affinity": sorted(os.sched_getaffinity(0)),
           "versions": {name: version(name) for name in ("numpy", "scipy", "torch", "torchvision", "Pillow",
                        "transformers", "threadpoolctl", "requests", "pytest")},
           "threadpools": threadpool_info(), "wall_seconds": perf_counter()-started,
           "controller_cpu_seconds": process_time()-cpu, "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for flag in ("source-cache", "target-cache", "source-assets", "target-assets", "mobile", "large", "dino", "minilm",
                 "selection", "selection-summary", "feature-cache", "output", "private"):
        p.add_argument(f"--{flag}", type=lambda value: Path(value).resolve(), required=True)
    with threadpool_limits(1):
        run(p.parse_args())
