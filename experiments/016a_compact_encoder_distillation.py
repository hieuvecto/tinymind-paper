"""Run the registered EXP016A screen against verified EXP006A and EXP008A inputs."""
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
import struct
import shutil
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_info, threadpool_limits

WORKER = run_path(str(Path(__file__).with_name("016a_image_worker.py")))
ROOT = Path(__file__).resolve().parents[1]
L = run_path(str(ROOT / "experiments/012a_local_pls_correction.py"))
A, H = L["A"], L["H"]
BASE = "revision-withheld"
ALPHAS = (0.01, 0.1, 1.0, 10.0)
SEED, DIM = 60611, 32
PROTOCOL_PATH = "protocols/016a_compact_encoder_distillation.md"
HISTORICAL = "results/015a_metrics.csv"


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def historical(path):
    pinned = L["git"]("show", f"{BASE}:{path}")
    if (ROOT / path).read_bytes() != pinned:
        raise ValueError(f"Historical artifact changed: {path}")
    return pinned


def verify_pixels(domain, assets, cache, evidence):
    source = domain == "006a"
    manifest = "006a_dataset_manifest.json" if source else "008a_dataset.json"
    specs = json.loads(historical(f"manifests/{manifest}"))
    index = json.loads((cache / f"{domain}_index.json").read_bytes())
    selection = assets / "selected_private.json"
    if H["file_hash"](selection) != specs["private_selection_sha256"]:
        raise ValueError(f"Private selection differs from historical manifest: {domain}")
    private = json.loads(selection.read_bytes())
    segment = slice(800) if source else slice(256, 456)
    expected_count = 800 if source else 200
    records, rows = index[segment], private[segment]
    if len(rows) != expected_count:
        raise ValueError(f"Wrong private cohort size: {domain}")
    paths = []
    combined = sha256()
    for row, record in zip(rows, records, strict=True):
        key = row["path"] if source else row["image_path"]
        path = (assets / "images" / key if source else assets / key).resolve()
        if not path.is_relative_to(assets.resolve()) or not path.is_file():
            raise FileNotFoundError(f"Verified private JPEG unavailable: {domain} row {len(paths)}")
        if source:
            if sha256(path.name.encode()).hexdigest() != record["source_id_sha256"]:
                raise ValueError("Flickr8k filename order differs")
        elif path.stem != f'{record["coco_image_id"]:012d}':
            raise ValueError("COCO image order differs")
        if H["file_hash"](path) != record["file_sha256"]:
            raise ValueError(f"JPEG hash mismatch: {domain} row {len(paths)}")
        image = WORKER["rgb"](path)
        pixel_hash = sha256(struct.pack("<II", *image.size) + image.tobytes()).hexdigest()
        if pixel_hash != record["decoded_rgb_sha256"]:
            raise ValueError(f"Decoded RGB hash mismatch: {domain} row {len(paths)}")
        combined.update(bytes.fromhex(record["file_sha256"]) + bytes.fromhex(pixel_hash))
        paths.append(path)
    evidence[f"{domain}_verified_pixels"] = {"images": len(paths), "ordered_jpeg_rgb_digest": combined.hexdigest(),
                                            "private_selection_sha256": specs["private_selection_sha256"]}
    return paths, records


def unit(rows):
    return L["unit"](rows)[0]


def m4(text, image):
    return A["fit"]("M4", A["view"](text), A["view"](image),
                    text, image, SEED, len(text), DIM, 3, None)[0]


def ridge(x, targets, alpha):
    features = unit(x)
    mean, bias = features.mean(0), targets.mean(0)
    centered = features - mean
    weights = solve(centered.T @ centered + alpha * np.eye(features.shape[1]),
                    centered.T @ (targets - bias), assume_a="pos")
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite Ridge head")
    return mean, weights, bias


def apply_head(features, head):
    mean, weights, bias = head
    return (unit(features) - mean) @ weights + bias


def folds(groups):
    unique = np.unique(groups)
    rng = np.random.Generator(np.random.PCG64(161011))
    for held in np.array_split(rng.permutation(unique), 3):
        validation = np.isin(groups, held)
        yield np.flatnonzero(~validation), np.flatnonzero(validation)


def rank(query, gallery):
    return H["rank_scores"](L["OLD"]["stable_scores"](query, gallery))


def validation(text, teacher, student, caption_classes):
    rows = []
    for fold, (train, valid) in enumerate(folds(np.arange(len(text)))):
        basis = m4(text[train], teacher[train])
        qt, yi = basis.project(text[train], teacher[train])
        queries = (text[valid] - basis.x_mean) @ basis.x_projection
        labels = np.asarray(caption_classes)[valid]
        positive = labels[:, None] == labels[None, :]
        for arm, targets in (("S", yi), ("C", qt)):
            for alpha in ALPHAS:
                head = ridge(student[train], unit(targets), alpha)
                ranks = rank(queries, apply_head(student[valid], head))
                score = float(positive[np.arange(len(valid)), ranks[:, 0]].mean())
                rows.append({"arm": arm, "fold": fold, "train_images": len(train),
                             "validation_images": len(valid), "alpha": alpha, "recall_at_1": score,
                             "train_ids_sha256": A["fingerprint"](train),
                             "validation_ids_sha256": A["fingerprint"](valid)})
    chosen = {}
    for arm in ("S", "C"):
        chosen[arm] = max(ALPHAS, key=lambda a: (
            np.mean([r["recall_at_1"] for r in rows if r["arm"] == arm and r["alpha"] == a]), a))
    return chosen, rows


def quality(lower, upper):
    if lower >= -0.02:
        return "PASS"
    return "FAIL" if upper < -0.02 else "INCONCLUSIVE"


def efficiency(speedup, smaller):
    if speedup is None or smaller is None:
        return "UNEVALUATED"
    return "PASS" if speedup >= 2 and smaller else "FAIL"


def bootstrap(groups):
    count = len(groups["S"])
    rng = np.random.Generator(np.random.PCG64(161031))
    draws = rng.integers(count, size=(10000, count))
    contrasts = {}
    for arm in ("T", "D", "C", "SHUFFLED"):
        deltas = (groups["S"] - groups[arm]) / 5
        limits = np.percentile(deltas[draws].mean(1), [2.5, 97.5])
        contrasts[f"S-{arm}"] = {"delta": float(deltas.mean()), "ci95": limits.tolist()}
    return contrasts


def private_head(path, head):
    np.savez(path, **dict(zip(("mean", "weights", "bias"), head, strict=True)))


def isolated_command(command, package_dirs, files):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise FileNotFoundError("bubblewrap is required for isolated student inference")
    prefix = [bwrap, "--unshare-user", "--unshare-pid", "--die-with-parent",
              "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/"]
    directories = ["/usr", "/lib", "/lib64", "/etc", "/sys", *package_dirs]
    for path in dict.fromkeys([*directories, *files]):
        if Path(path).exists():
            prefix.extend(["--ro-bind", str(path), str(path)])
    return [*prefix, "--", *command]


def child(processes, config):
    worker = ROOT / "experiments/016a_image_worker.py"
    offline = ROOT / "scripts/006a_offline.py"
    command = [sys.executable, str(offline), str(worker)]
    if config["mode"] == "S":
        config["parent_mount_namespace"] = os.readlink("/proc/self/ns/mnt")
        extra_packages = [Path(p).resolve() for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        command = isolated_command(command, [sys.prefix, *extra_packages], [
            offline, worker, *map(Path, config["images"]), Path(config["checkpoint"]), Path(config["head"])
        ])
    proc = subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    processes.callback(stop_child, proc)
    return proc, request(proc, json.dumps(config))


def stop_child(proc):
    if proc.poll() is None:
        proc.stdin.write("stop\n")
        proc.stdin.flush()
    proc.wait(timeout=15)
    proc.stdin.close()
    proc.stdout.close()
    if proc.returncode:
        raise RuntimeError(f"Image worker failed with exit {proc.returncode}")


def request(proc, payload):
    proc.stdin.write(payload + "\n")
    proc.stdin.flush()
    reply = proc.stdout.readline()
    if not reply:
        raise RuntimeError("Image worker exited before sending result")
    return json.loads(reply)


def benchmark(args, paths, heads, gallery):
    files = {}
    for arm, head in heads.items():
        files[arm] = args.private / f"{arm}_image_head.npz"
        private_head(files[arm], head)
    teacher_gallery = args.private / "teacher_gallery.npy"
    np.save(teacher_gallery, gallery)
    checkpoints = {"S": args.mobile, "T": args.dino}
    probes = {"dinov2_weights": str(args.dino / "model.safetensors"),
              "dinov2_activations": str(args.target_cache / "dinov2_image.npy"),
              "teacher_gallery": str(teacher_gallery)}
    if not all(Path(p).is_file() for p in probes.values()):
        raise FileNotFoundError("Cannot prove teacher asset denial without live probe files")
    measurements, metadata, workers, rebuilt = [], {}, {}, None
    with ExitStack() as stack:
        for arm in ("T", "S"):
            workers[arm], metadata[arm] = child(stack, {
                "mode": arm, "images": [str(p) for p in paths],
                "checkpoint": str(checkpoints[arm]), "head": str(files[arm]),
                "probes": probes if arm == "S" else {},
            })
        for arm in ("T", "S"):
            result = request(workers[arm], "warmup")
            if arm == "S":
                rebuilt = np.array(result["vectors"])
        for number, order in enumerate((("T", "S"), ("S", "T"), ("T", "S")), 1):
            for slot, arm in enumerate(order, 1):
                result = request(workers[arm], "pass")
                values = np.array(result["vectors"])
                if len(result["seconds"]) != len(paths) or not np.isfinite(values).all():
                    raise ValueError("Invalid benchmark output")
                if arm == "S" and not np.array_equal(values, rebuilt):
                    raise ValueError("Standalone MobileNet gallery changed across passes")
                metadata[arm]["peak_rss_kib"] = result["rss_kib"]
                measurements.extend({"arm": arm, "pass": number, "slot": slot, "image_ordinal": i,
                                     "seconds": seconds} for i, seconds in enumerate(result["seconds"]))
                print(f"Completed image timing pass {number} for {arm}", flush=True)
    for arm, facts in metadata.items():
        latencies = [r["seconds"] for r in measurements if r["arm"] == arm]
        facts["latency_p50_seconds"], facts["latency_p95_seconds"] = np.percentile(latencies, [50, 95]).tolist()
        facts["deployed_bytes"] = sum(facts["deployment"].values())
    return rebuilt, metadata, measurements


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    args.output.mkdir(parents=True)
    args.private.mkdir(parents=True, mode=0o700)
    out = args.output
    started, cpu = perf_counter(), process_time()
    evidence, stage = {}, "input verification"
    try:
        source, _ = L["cache"]("006a", args.source_cache, evidence)
        target, positives = L["cache"]("008a", args.target_cache, evidence)
        source_paths, source_index = verify_pixels("006a", args.source_assets, args.source_cache, evidence)
        target_paths, _ = verify_pixels("008a", args.target_assets, args.target_cache, evidence)
        if H["file_hash"](args.mobile) != WORKER["CHECKPOINT"]:
            raise ValueError("MobileNet checkpoint digest mismatch")
        evidence["mobilenet"] = {"sha256": WORKER["CHECKPOINT"], "bytes": args.mobile.stat().st_size}
        records = json.loads(historical("manifests/006a_model_manifest.json"))
        for spec in records["dinov2"]["files"]:
            path = args.dino / spec["path"]
            if H["file_hash"](path) != spec["sha256"] or path.stat().st_size != spec["bytes"]:
                raise ValueError(f"Pinned DINOv2 artifact differs: {spec['path']}")
        evidence["dinov2"] = records["dinov2"]
        write_json(out / "016a_inputs.json", evidence)
        print("Verified numerical caches and all 1,000 local JPEG and decoded RGB fingerprints", flush=True)

        stage = "historical parity"
        ids = A["training_order"](SEED, 800)
        source_text, teacher_source = (values[ids] for values in source)
        fit_started = perf_counter()
        teacher = m4(source_text, teacher_source)
        teacher_fit = perf_counter() - fit_started
        tq, tg = teacher.project(*target)
        teacher_ranking = rank(tq, tg)
        parity_stats, _ = L["summarize"](teacher_ranking, positives)
        reference = next(row for row in csv.DictReader(historical(HISTORICAL).decode().splitlines())
                         if (row["method"], row["pairs"], row["dimension"], row["seed"]) == ("M4", "800", "32", "60611"))
        parity = [{"metric": key, "archived": float(reference[key]), "observed": value,
                   "abs_error": abs(float(reference[key]) - value)} for key, value in parity_stats.items()]
        write_rows(out / "016a_parity.csv", parity)
        if max(row["abs_error"] for row in parity) > 1e-12:
            raise ValueError("Historical M4 parity failed")
        print("All six historical M4 metrics match within 1e-12", flush=True)

        stage = "source encoding and validation"
        torch = WORKER["torch_cpu"]()
        started_mobile = perf_counter()
        model, embed, _ = WORKER["mobile"](args.mobile)
        with torch.inference_mode():
            mobile_source = np.array([embed(WORKER["rgb"](source_paths[i])) for i in ids], dtype=np.float64)
        mobile_source_seconds = perf_counter() - started_mobile
        fit_started = perf_counter()
        selection, validation_rows = validation(source_text, teacher_source, mobile_source,
                                               [source_index[i]["caption_classes"][0] for i in ids])
        write_rows(out / "016a_validation.csv", validation_rows)
        tx, ty = teacher.project(source_text, teacher_source)
        pairs = A["shuffled_indices"](np.random.Generator(np.random.PCG64(161021)), len(ids))
        heads = {
            "S": ridge(mobile_source, unit(ty), selection["S"]),
            "C": ridge(mobile_source, unit(tx), selection["C"]),
            "SHUFFLED": ridge(mobile_source, unit(ty[pairs]), selection["S"]),
        }
        direct = m4(source_text, mobile_source)
        training_seconds = perf_counter() - fit_started
        lock = {"alphas": selection, "target_fit_pairs": 0, "source_images": 800,
                "derangement_sha256": A["fingerprint"](pairs), "derangement_fixed_points": int(np.sum(pairs == np.arange(800))),
                "source_order_sha256": A["fingerprint"](ids),
                "head_fingerprints": {arm: [sha256(np.asarray(v, dtype="<f8").tobytes()).hexdigest() for v in head] for arm, head in heads.items()}}
        write_json(out / "016a_training_lock.json", lock)
        print(f"Locked source-only fits and alpha values {selection}", flush=True)

        stage = "held-out quality"
        with torch.inference_mode():
            sm = np.array([embed(WORKER["rgb"](path)) for path in target_paths], dtype=np.float64)
        del model, embed
        dq, dg = direct.project(target[0], sm)
        galleries = {arm: apply_head(sm, head) for arm, head in heads.items()}
        ranks = {"T": teacher_ranking, "D": rank(dq, dg)}
        ranks.update({arm: rank(tq, features) for arm, features in galleries.items()})
        metrics, grouped_rows, groups = [], [], {}
        for arm, ordering in ranks.items():
            tick = perf_counter()
            stats, group = L["summarize"](ordering, positives)
            metrics.append({"arm": arm, **stats, "target_fit_pairs": 0,
                            "metrics_seconds": perf_counter() - tick, "ranks_sha256": A["fingerprint"](ordering)})
            groups[arm] = group
            grouped_rows.extend({"arm": arm, "image_ordinal": i, "hits_at_1": int(n)} for i, n in enumerate(group))
        write_rows(out / "016a_metrics.csv", metrics)
        write_rows(out / "016a_groups.csv", grouped_rows)
        contrasts = bootstrap(groups)
        stage = "standalone and cost"
        rebuilt, cost, measurements = benchmark(args, target_paths, {
            "T": (teacher.y_mean, teacher.y_projection, np.zeros(DIM)), "S": heads["S"]
        }, unit(tg))
        rebuilt_ranking = rank(tq, rebuilt)
        if not np.array_equal(rebuilt_ranking, ranks["S"]):
            raise ValueError("Standalone image worker did not reproduce exact student ranking")
        max_error = float(np.max(np.abs(rebuilt - unit(galleries["S"]))))
        write_rows(out / "016a_image_timings.csv", measurements)
        bytes_text = sum(spec["bytes"] for spec in records["minilm"]["files"])
        cached_metrics = {}
        for arm, query, gallery in [("T", tq, tg), ("S", tq, galleries["S"])]:
            rank(query, gallery)
            cached = []
            for _ in range(3):
                tick = perf_counter()
                rank(query, gallery)
                cached.append(perf_counter() - tick)
            cached_metrics[arm] = cached
        shared = {"minilm_manifest_file_bytes": bytes_text, "cached_query_rows": len(tq),
                  "shared_text_projection_bytes": teacher.x_mean.nbytes + teacher.x_projection.nbytes,
                  "cached_projected_query_bytes": tq.nbytes,
                  "historical_text_encoding": "EXP008A logs/008a_encoding.log: 2280 MiniLM rows in 11.31 s",
                  "cached_full_retrieval_seconds": cached_metrics}
        write_json(out / "016a_cost.json", {"image_workers": cost, "common_text": shared,
                   "source_mobile_load_and_inference_seconds": mobile_source_seconds,
                   "cached_teacher_full_basis_fit_seconds": teacher_fit,
                   "fold_validation_and_full_head_fit_seconds": training_seconds,
                   "teacher_supervision": "Historical source DINOv2 cache reused; building it is an offline prerequisite."})
        speedup = cost["T"]["latency_p50_seconds"] / cost["S"]["latency_p50_seconds"]
        smaller = cost["S"]["deployed_bytes"] < cost["T"]["deployed_bytes"]
        q, e = quality(*contrasts["S-T"]["ci95"]), efficiency(speedup, smaller)
        write_json(out / "016a_screen.json", {"quality": q, "efficiency": e, "contrasts": contrasts,
                   "image_targets_added_value": all(contrasts[f"S-{arm}"]["ci95"][0] > 0 for arm in ("D", "C", "SHUFFLED")),
                   "recommend_replacement": q == e == "PASS", "latency_speedup": speedup,
                   "standalone": {"ranks_identical": True, "max_gallery_element_error": max_error,
                                  "isolation": cost["S"]["isolation"]},
                   "parity_max_error": max(row["abs_error"] for row in parity),
                   "bootstrap_draws": 10000, "bootstrap_seed": 161031,
                   "conditioning": "fixed reused gallery and fixed fits"})
        print(f"Quality {q}; efficiency {e}", flush=True)
    except Exception as error:
        # Keep prior stage outputs without claiming verified quality or cost.
        status = "BLOCKED" if stage == "input verification" and isinstance(error, (FileNotFoundError, ImportError)) else "INVALID"
        write_json(out / "016a_screen.json", {"quality": status, "efficiency": "UNEVALUATED", "stage": stage,
                                             "failure": type(error).__name__})
        raise
    finally:
        write_json(out / "016a_environment.json", {
            "base": BASE, "protocol": L["git"]("log", "-1", "--format=%H", "--", PROTOCOL_PATH).decode().strip(),
            "run_revision": L["git"]("rev-parse", "HEAD").decode().strip(),
            "python": platform.python_version(), "system": platform.platform(), "cpu": A["cpu_description"](),
            "packages": {pkg: version(pkg) for pkg in ("numpy", "scipy", "torch", "torchvision", "transformers", "Pillow", "threadpoolctl")},
            "blas": threadpool_info(), "wall_seconds": perf_counter() - started,
            "parent_cpu_seconds": process_time() - cpu, "parent_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
        })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for flag in ("source-cache", "target-cache", "source-assets", "target-assets", "mobile", "dino", "output", "private"):
        cli.add_argument(f"--{flag}", type=lambda p: Path(p).resolve(), required=True)
    with threadpool_limits(1):
        run(cli.parse_args())
