"""EXP016B locked matched factorial and isolated deployment measurement."""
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
A = run_path(str(ROOT / "experiments/016a_compact_encoder_distillation.py"))
M = run_path(str(ROOT / "experiments/016b_mobilenet_model.py"))
T = M["torch"]
L, H = A["L"], A["H"]
BASE = "revision-withheld"
PROTOCOL = "protocols/016b_mobilenet_final_stage.md"
SEEDS, BUDGETS = M["SEEDS"], M["BUDGETS"]
FACTORIAL = ("F_LINEAR", "F_GELU", "T_LINEAR", "T_GELU")
CONTROLS = ("T_TEXT", "T_SHUFFLED")
write = A["write_json"]
rows = A["write_rows"]


def archive(name):
    old = L["git"]("show", f"{BASE}:results/016a_{name}")
    return old.decode().splitlines()


def verify(args, output):
    evidence = {}
    source, _ = L["cache"]("006a", args.source_cache, evidence)
    target, positives = L["cache"]("008a", args.target_cache, evidence)
    source_paths, _ = A["verify_pixels"]("006a", args.source_assets, args.source_cache, evidence)
    gallery_paths, _ = A["verify_pixels"]("008a", args.target_assets, args.target_cache, evidence)
    if H["file_hash"](args.mobile) != A["WORKER"]["CHECKPOINT"]:
        raise ValueError("MobileNet checkpoint hash mismatch")
    reference = json.loads("\n".join(archive("inputs.json")))
    for key, value in evidence.items():
        if reference[key] != value:
            raise ValueError(f"EXP016A input fingerprint differs: {key}")
    for spec in reference["dinov2"]["files"]:
        path = args.dino / spec["path"]
        if H["file_hash"](path) != spec["sha256"] or path.stat().st_size != spec["bytes"]:
            raise ValueError(f"DINOv2 file differs: {spec['path']}")
    evidence.update({key: reference[key] for key in ("mobilenet", "dinov2")})
    evidence["historical_artifacts"] = {
        name: sha256(L["git"]("show", f"{BASE}:results/016a_{name}")).hexdigest()
        for name in ("metrics.csv", "groups.csv", "inputs.json", "training_lock.json")
    }
    write(output / "016b_inputs.json", evidence)
    return source, target, source_paths, gallery_paths, positives


def encode(base, embed, transform, paths):
    prefix = base.features[:12]
    intermediates, pooled = [], []
    max_error = 0.
    with T.inference_mode():
        for path in paths:
            image = A["WORKER"]["rgb"](path)
            activation = prefix(transform(image).unsqueeze(0))
            raw = embed(image)
            split = base.avgpool(base.features[12](activation)).flatten(1)[0].numpy()
            max_error = max(max_error, float(np.max(np.abs(split - raw))))
            intermediates.append(activation[0])
            pooled.append(raw)
    if max_error > 1e-6:
        raise ValueError("Frozen split feature path differs from archived MobileNet path")
    return T.stack(intermediates), T.from_numpy(np.stack(pooled)), max_error


def historical_parity(source_text, source_image, target, src_mobile, gallery_mobile, positives, output):
    teacher = A["m4"](source_text, source_image)
    tx, ty = teacher.project(source_text, source_image)
    tq, tg = teacher.project(*target)
    historical_alpha = json.loads("\n".join(archive("training_lock.json")))["alphas"]["S"]
    if historical_alpha != 1:
        raise ValueError("Unexpected historical Ridge alpha")
    sv, gv = (v.numpy().astype(np.float64) for v in (src_mobile, gallery_mobile))
    ridge = A["ridge"](sv, A["unit"](ty), historical_alpha)
    direct = A["m4"](source_text, sv)
    dq, dg = direct.project(target[0], gv)
    rank = A["rank"]
    candidates = {"T": rank(tq, tg), "S": rank(tq, A["apply_head"](gv, ridge)), "D": rank(dq, dg)}
    old_metrics = {row["arm"]: row for row in csv.DictReader(archive("metrics.csv"))}
    old_counts = {arm: [] for arm in candidates}
    for row in csv.DictReader(archive("groups.csv")):
        if row["arm"] in old_counts:
            group = old_counts[row["arm"]]
            if len(group) != int(row["image_ordinal"]):
                raise ValueError("Historical grouped row order differs")
            group.append(int(row["hits_at_1"]))
    parity, matched = [], {}
    for arm, ranking in candidates.items():
        metrics, counts = L["summarize"](ranking, positives)
        matches = np.array_equal(counts, old_counts[arm])
        matched[arm] = matches
        for key, value in metrics.items():
            archived = float(old_metrics[arm][key])
            parity.append({"arm": arm, "metric": key, "archived": archived, "observed": value,
                           "absolute_error": abs(archived - value), "grouped_counts_equal": matches})
    rows(output / "016b_parity.csv", parity)
    if not all(matched.values()) or max(row["absolute_error"] for row in parity) > 1e-12:
        raise ValueError("Historical T, S or D parity failed")
    print("Historical parity: 18 metrics and 600 grouped counts matched", flush=True)
    return teacher, tq, tg, tx, ty, candidates


def predict(student, values):
    with T.inference_mode():
        return np.stack([student(row.unsqueeze(0))[0].numpy() for row in values])


def fit(base, prefix, pooled, tx, ty, output):
    models, losses, audit = {}, [], []
    initial_base = M["state_hashes"](base)
    permutation = A["A"]["shuffled_indices"](np.random.Generator(np.random.PCG64(162021)), 800)
    targets = {"T_TEXT": tx, "T_SHUFFLED": ty[permutation]}
    pair_heads = {}
    for budget in BUDGETS:
        for seed in SEEDS:
            order = M["schedule"](seed, budget)
            for arm in (*FACTORIAL, *CONTROLS) if budget == 800 else FACTORIAL:
                tuned, _ = M["ARMS"][arm]
                fit_started = perf_counter()
                inputs = (prefix if tuned else pooled)[:budget]
                target = T.from_numpy(A["unit"](targets.get(arm, ty)[:budget]).astype(np.float32))
                model, trace, initial, updated, count = M["train"](base, arm, seed, order, inputs, target)
                head_start = {k: v for k, v in initial.items() if k.startswith("head.")}
                if pair_heads.setdefault(seed, head_start) != head_start:
                    raise ValueError("Initial head pairing failed")
                M["changes"](initial_base, M["state_hashes"](base), set())
                model.requires_grad_(False)
                common = {"arm": arm, "pairs": budget, "seed": seed, "teacher_fit_pairs": 800}
                models[budget, seed, arm] = model
                losses.extend({**common, "update": i, "loss": value} for i, value in enumerate(trace, 1))
                audit.append({**common, "fit_seconds": perf_counter() - fit_started,
                              "head_parameters": count, "permitted_changes": updated,
                              "batch_sha256": A["A"]["fingerprint"](order),
                              "head_initial_sha256": head_start,
                              "final_state_sha256": M["state_hashes"](model),
                              "unchanged_base_and_running_buffers": True})
            print(f"Completed all fits at budget {budget}, seed {seed}", flush=True)
    rows(output / "016b_training_loss.csv", losses)
    write(output / "016b_training_audit.json", {"fits": audit, "updates": M["UPDATES"],
          "derangement_sha256": A["A"]["fingerprint"](permutation),
          "derangement_fixed_points": int(np.sum(permutation == np.arange(800)))})
    return models


def bootstrap(groups):
    draws = np.random.Generator(np.random.PCG64(162031)).integers(0, 200, size=(10000, 200))

    def stack(arm, budget):
        if arm in ("T", "S", "D"):
            return np.tile(groups[800, 60611, arm], (len(SEEDS), 1))
        return np.stack([groups[budget, seed, arm] for seed in SEEDS])

    def summary(deltas):
        values = deltas / 5
        cluster = values.mean(axis=0)
        return {"delta": float(cluster.mean()),
                "ci95": np.percentile(cluster[draws].mean(axis=1), [2.5, 97.5]).tolist(),
                "per_seed_delta": dict(zip(map(str, SEEDS), map(float, values.mean(axis=1)), strict=True))}

    effects = {}
    for n in BUDGETS:
        tune_gelu = stack("T_GELU", n) - stack("F_GELU", n)
        tune_linear = stack("T_LINEAR", n) - stack("F_LINEAR", n)
        effects[str(n)] = {
            "tuning_gelu": summary(tune_gelu), "tuning_linear": summary(tune_linear),
            "head_frozen": summary(stack("F_GELU", n) - stack("F_LINEAR", n)),
            "head_tuned": summary(stack("T_GELU", n) - stack("T_LINEAR", n)),
            "interaction": summary(tune_gelu - tune_linear),
        }
    comparisons = {f"T_GELU_minus_{arm}": summary(stack("T_GELU", 800) - stack(arm, 800))
                   for arm in ("S", "T", "D", *CONTROLS)}
    return effects, comparisons


def decision(delta, lower, upper):
    if delta >= .02 and lower > 0:
        return "PASS"
    return "FAIL" if upper < .02 else "INCONCLUSIVE"


def student_child(stack, args, seed, model, paths, probes):
    directory = ROOT / "experiments"
    worker = directory / "016b_image_worker.py"
    offline = ROOT / "scripts/006a_offline.py"
    state = args.private / f"tuned_{seed}.pt"
    T.save(model.state_dict(), state)
    config = {"seed": seed, "checkpoint": str(args.mobile), "state": str(state),
              "images": [str(p) for p in paths], "probes": probes,
              "parent_mount_namespace": os.readlink("/proc/self/ns/mnt")}
    deps = [Path(p).resolve() for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    cmd = A["isolated_command"]([sys.executable, str(offline), str(worker)], [sys.prefix, *deps], [
        offline, worker, directory / "016b_mobilenet_model.py", directory / "016a_image_worker.py",
        args.mobile, state, *paths
    ])
    proc = subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    stack.callback(A["stop_child"], proc)
    return proc, A["request"](proc, json.dumps(config))


def unpack_student_gallery(response):
    # The worker emits float32 Torch results through JSON numbers. Keep the
    # original dtype for the historical normalization and stable ranking.
    return np.asarray(response["vectors"], dtype=np.float32)


def deployment(args, paths, teacher, teacher_gallery, cached_prefix, models, query, rankings):
    teacher_head = args.private / "teacher_head.npz"
    A["private_head"](teacher_head, (teacher.y_mean, teacher.y_projection, np.zeros(32)))
    probes = {"DINOv2_weights": str(args.dino / "model.safetensors"),
              "DINOv2_activations": str(args.target_cache / "dinov2_image.npy"),
              "teacher_gallery": str(args.private / "teacher_gallery.npy"),
              "stored_prefix_activation": str(args.private / "prefix_sample.pt")}
    np.save(probes["teacher_gallery"], teacher_gallery)
    T.save(cached_prefix[:1].clone(), probes["stored_prefix_activation"])
    if not all(Path(value).is_file() for value in probes.values()):
        raise ValueError("Missing live isolation probe")
    verified, measurements, timing = {}, [], {}
    send = A["request"]
    for seed in SEEDS:
        with ExitStack() as stack:
            if seed == SEEDS[0]:
                tw, timing["T"] = A["child"](stack, {
                    "mode": "T", "images": [str(p) for p in paths], "checkpoint": str(args.dino),
                    "head": str(teacher_head), "probes": {}
                })
            student, metadata = student_child(stack, args, seed, models[800, seed, "T_GELU"], paths, probes)
            if seed == SEEDS[0]:
                send(tw, "warmup")
            rebuilt = unpack_student_gallery(send(student, "warmup"))
            ranks = A["rank"](query, rebuilt)
            if not np.array_equal(ranks, rankings[800, seed, "T_GELU"]):
                raise ValueError(f"Standalone student rankings differ at seed {seed}")
            verified[str(seed)] = {"ranks_identical": True, **metadata["isolation"],
                                   "ranking_sha256": A["A"]["fingerprint"](ranks)}
            if seed != SEEDS[0]:
                continue
            timing["S"] = metadata
            workers = {"T": tw, "S": student}
            for number, order in enumerate((("T", "S"), ("S", "T"), ("T", "S")), 1):
                for slot, arm in enumerate(order, 1):
                    response = send(workers[arm], "pass")
                    values = unpack_student_gallery(response) if arm == "S" else np.array(response["vectors"])
                    seconds = response["seconds"]
                    if len(seconds) != len(paths) or not np.isfinite(values).all() or not all(x > 0 for x in seconds):
                        raise ValueError("Invalid timing response")
                    if arm == "S" and not np.array_equal(values, rebuilt):
                        raise ValueError("Student gallery changed across benchmark passes")
                    timing[arm]["peak_rss_kib"] = response["rss_kib"]
                    measurements.extend({"arm": arm, "pass": number, "slot": slot, "image_ordinal": i, "seconds": t}
                                        for i, t in enumerate(seconds))
                    print(f"CPU timing pass {number}, {arm} complete", flush=True)
    for arm, data in timing.items():
        latency = [r["seconds"] for r in measurements if r["arm"] == arm]
        data["p50_seconds"], data["p95_seconds"] = np.percentile(latency, [50, 95]).tolist()
        data["deployed_bytes"] = sum(data["deployment"].values())
    return verified, measurements, timing


def run(args):
    args.output.mkdir(parents=True)
    args.private.mkdir(parents=True, mode=0o700)
    out = args.output
    start, cpu = perf_counter(), process_time()
    stage = "verification"
    try:
        source, target, sp, gp, positives = verify(args, out)
        print("Verified historical pixels, cache fingerprints, backbone and checkpoint", flush=True)
        A["WORKER"]["torch_cpu"]()
        T.use_deterministic_algorithms(True)
        base, embed, transform, _ = M["load_base"](args.mobile)
        ids = A["A"]["training_order"](60611, 800)
        source_text, source_image = (value[ids] for value in source)
        tick = perf_counter()
        source_prefix, source_pool, source_error = encode(base, embed, transform, [sp[i] for i in ids])
        gallery_prefix, gallery_pool, gallery_error = encode(base, embed, transform, gp)
        encoding = perf_counter() - tick
        write(out / "016b_prefix.json", {"cache": "private in-memory float32", "shape": list(source_prefix.shape),
              "source_bytes": source_prefix.numel() * source_prefix.element_size(),
              "gallery_bytes": gallery_prefix.numel() * gallery_prefix.element_size(),
              "source_max_error": source_error, "gallery_max_error": gallery_error, "seconds": encoding})
        stage = "historical parity"
        teacher, tq, tg, tx, ty, past = historical_parity(
            source_text, source_image, target, source_pool, gallery_pool, positives, out)
        stage = "training"
        fit_started = perf_counter()
        models = fit(base, source_prefix, source_pool, tx, ty, out)
        fit_seconds = perf_counter() - fit_started
        del source_prefix, source_pool
        stage = "evaluation"
        rankings = {(800, 60611, arm): ranks for arm, ranks in past.items()}
        for key, model in models.items():
            inputs = gallery_prefix if model.tuned else gallery_pool
            rankings[key] = A["rank"](tq, predict(model, inputs))
        metrics, groups, grouped_rows = [], {}, []
        for (budget, seed, arm), ranking in rankings.items():
            key = {"arm": arm, "student_pairs": 0 if arm == "T" else budget, "teacher_pairs": 0 if arm == "D" else 800, "seed": seed}
            stats, group = L["summarize"](ranking, positives)
            metrics.append({**key, **stats, "target_fit_pairs": 0, "ranks_sha256": A["A"]["fingerprint"](ranking)})
            grouped_rows.extend({**key, "image_ordinal": i, "hits_at_1": int(n)} for i, n in enumerate(group))
            groups[budget, seed, arm] = group
        rows(out / "016b_metrics.csv", metrics)
        rows(out / "016b_groups.csv", grouped_rows)
        effects, comparisons = bootstrap(groups)
        primary = effects["800"]["tuning_gelu"]
        quality = A["quality"](*comparisons["T_GELU_minus_T"]["ci95"])
        result = {"primary": decision(primary["delta"], *primary["ci95"]), "primary_contrast": primary,
                  "effects_by_budget": effects, "comparisons_at_800": comparisons, "quality_vs_T": quality,
                  "image_target_effect": all(comparisons[f"T_GELU_minus_{a}"]["ci95"][0] > 0 for a in CONTROLS),
                  "bootstrap": {"draws": 10000, "seed": 162031, "fixed_gallery_and_fits": True},
                  "efficiency": "UNEVALUATED"}
        write(out / "016b_screen.json", result)
        stage = "deployment"
        verified, measurements, costs = deployment(args, gp, teacher, A["unit"](tg), gallery_prefix, models, tq, rankings)
        rows(out / "016b_image_timings.csv", measurements)
        ratio = costs["T"]["p50_seconds"] / costs["S"]["p50_seconds"]
        result.update({"efficiency": A["efficiency"](ratio, costs["S"]["deployed_bytes"] < costs["T"]["deployed_bytes"]),
                       "median_image_speedup": ratio, "standalone": verified})
        write(out / "016b_cost.json", {"image_workers": costs, "benchmark_student_seed": SEEDS[0],
              "historical_teacher_pairs": 800, "paired_fits_seconds": fit_seconds,
              "common_text": "Frozen MiniLM and historical M4 projection are shared; excluded from image timing."})
        write(out / "016b_screen.json", result)
        print(f"Primary {result['primary']}; quality {quality}; efficiency {result['efficiency']}", flush=True)
    except Exception as error:
        status = "BLOCKED" if isinstance(error, FileNotFoundError) else "INVALID"
        write(out / "016b_failure.json", {"status": status, "stage": stage, "error": type(error).__name__})
        raise
    finally:
        write(out / "016b_environment.json", {"base": BASE,
              "protocol": L["git"]("log", "-1", "--format=%H", "--", PROTOCOL).decode().strip(),
              "implementation": L["git"]("rev-parse", "HEAD").decode().strip(), "python": platform.python_version(),
              "system": platform.platform(), "cpu": A["A"]["cpu_description"](), "affinity": sorted(os.sched_getaffinity(0)),
              "versions": {name: version(name) for name in ("numpy", "scipy", "torch", "torchvision", "Pillow", "transformers", "threadpoolctl", "pytest")},
              "threadpools": threadpool_info(), "wall_seconds": perf_counter()-start,
              "controller_cpu_seconds": process_time()-cpu, "controller_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for flag in ("source-cache", "target-cache", "source-assets", "target-assets", "mobile", "dino", "output", "private"):
        parser.add_argument(f"--{flag}", type=lambda p: Path(p).resolve(), required=True)
    with threadpool_limits(1):
        run(parser.parse_args())
