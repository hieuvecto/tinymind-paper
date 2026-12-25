"""Locked EXP016C Ridge scaling screen on verified Flickr8k and COCO assets."""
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
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
A = run_path(str(ROOT / "experiments/016a_compact_encoder_distillation.py"))
P = run_path(str(ROOT / "scripts/016c_select.py"))
L, H, W = A["L"], A["H"], A["WORKER"]
BASE = P["BASE"]
SEEDS, BUDGETS = P["SEEDS"], P["BUDGETS"]
R0 = 60611
OUT = "016c_"


def historical(path):
    raw = L["git"]("show", f"{BASE}:{path}")
    return raw.decode().splitlines()


def inputs(args):
    cache_evidence = {}
    source, _ = L["cache"]("006a", args.source_cache, cache_evidence)
    target, positives = L["cache"]("008a", args.target_cache, cache_evidence)
    sp, _ = A["verify_pixels"]("006a", args.source_assets, args.source_cache, cache_evidence)
    gp, _ = A["verify_pixels"]("008a", args.target_assets, args.target_cache, cache_evidence)
    verified = json.loads("\n".join(historical("results/016a_inputs.json")))
    if any(value != verified[key] for key, value in cache_evidence.items()) or H["file_hash"](args.mobile) != W["CHECKPOINT"]:
        raise ValueError("Historical EXP016A input fingerprints differ")
    models = json.loads("\n".join(historical("manifests/006a_model_manifest.json")))
    for key, directory in (("dinov2", args.dino), ("minilm", args.minilm)):
        for record in models[key]["files"]:
            file = directory / record["path"]
            if file.stat().st_size != record["bytes"] or H["file_hash"](file) != record["sha256"]:
                raise ValueError(f"Pinned {key} model file mismatch: {record['path']}")
    summary = json.loads(args.selection_summary.read_bytes())
    ledger_sha = H["file_hash"](args.selection)
    if ledger_sha != summary["private_selection_sha256"]:
        raise ValueError("Private selection changed after it was locked")
    ledger = json.loads(args.selection.read_bytes())
    if ledger["budgets"] != summary["feasible_budgets"] or ledger["budgets"] != [
            n for n in BUDGETS if n-800 <= len(ledger["eligible_sorted"])]:
        raise ValueError("Cohort budget mismatch")
    ordered = ledger["eligible_sorted"]
    if ordered != sorted(set(ordered)):
        raise ValueError("Eligibility ledger is not sorted and unique")
    for seed in SEEDS:
        order = ledger["orders"][str(seed)]
        if order != P["choose"](ordered, max(ledger["budgets"])-800, seed):
            raise ValueError("Locked selection draw differs from preregistered permutation")
    if set(ledger["selected"]) != set().union(*map(set, ledger["orders"].values())):
        raise ValueError("Selected photo membership differs")
    rows = sorted(ledger["selected"].items())
    for name, rec in rows:
        path = Path(rec["path"])
        if path.name != name or H["file_hash"](path) != rec["file_sha256"] or P["PREPARE"]["rgb_hash"](path) != rec["decoded_rgb_sha256"]:
            raise ValueError("Locked selection JPEG identity changed")
    cache_evidence.update({"mobile_sha256": W["CHECKPOINT"], "model_manifest": models,
                           "selection_ledger_sha256": ledger_sha})
    return source, target, sp, gp, positives, ledger, cache_evidence


def mobile_features(model, paths, torch):
    with torch.inference_mode():
        return np.stack([model(W["rgb"](path)) for path in paths]).astype(np.float64)


def historical_parity(source_text, source_image, target, source_mobile, gallery_mobile, positives):
    teacher = A["m4"](source_text, source_image)
    q, y = teacher.project(*target)
    _, train_y = teacher.project(source_text, source_image)
    train_y = A["unit"](train_y)
    original = A["ridge"](source_mobile, train_y, 1)
    direct = A["m4"](source_text, source_mobile)
    dq, dy = direct.project(target[0], gallery_mobile)
    rank = A["rank"]
    ranks = {"T": rank(q, y), "S": rank(q, A["apply_head"](gallery_mobile, original)), "D": rank(dq, dy)}
    reference = {row["arm"]: row for row in csv.DictReader(historical("results/016a_metrics.csv"))}
    grouped = {arm: [] for arm in ranks}
    for row in csv.DictReader(historical("results/016a_groups.csv")):
        if row["arm"] in grouped:
            counts = grouped[row["arm"]]
            if len(counts) != int(row["image_ordinal"]):
                raise ValueError("Historical group order differs")
            counts.append(int(row["hits_at_1"]))
    evidence = []
    for arm, ranking in ranks.items():
        metrics, hits = L["summarize"](ranking, positives)
        groups_match = np.array_equal(hits, grouped[arm])
        hash_match = A["A"]["fingerprint"](ranking) == reference[arm]["ranks_sha256"]
        for metric, value in metrics.items():
            expected = float(reference[arm][metric])
            evidence.append({"arm": arm, "metric": metric, "archived": expected, "observed": value,
                             "absolute_error": abs(expected-value), "groups_match": groups_match,
                             "ranking_sha256_match": hash_match})
    return teacher, q, y, train_y, ranks, evidence


def parity_passes(rows):
    return len(rows) == 18 and all(np.isfinite(r["absolute_error"]) and r["absolute_error"] <= 1e-12
                                   and r["groups_match"] and r["ranking_sha256_match"] for r in rows)


def encode_teacher(args, names, records, torch):
    from transformers import AutoImageProcessor, AutoModel

    started = perf_counter()
    processor = AutoImageProcessor.from_pretrained(args.dino, use_fast=False, local_files_only=True)
    dino = AutoModel.from_pretrained(args.dino, local_files_only=True, use_safetensors=True).eval().requires_grad_(False)
    load_seconds = perf_counter()-started
    started = perf_counter()
    features = []
    with torch.inference_mode():
        for offset in range(0, len(names), 16):
            batch = [W["rgb"](records[name]["path"]) for name in names[offset:offset+16]]
            data = processor(images=batch, return_tensors="pt")
            features.append(dino(**data).last_hidden_state[:, 0].numpy())
            if offset % 800 == 0:
                print(f"Teacher encoding {offset+len(batch)}/{len(names)}", flush=True)
    return np.concatenate(features), {"load_seconds": load_seconds, "encode_seconds": perf_counter()-started}


def encode_text(args, names, records, torch):
    from transformers import AutoModel, AutoTokenizer

    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.minilm, local_files_only=True)
    model = AutoModel.from_pretrained(args.minilm, local_files_only=True, use_safetensors=True).eval().requires_grad_(False)
    load_seconds = perf_counter()-started
    started = perf_counter()
    features = []
    with torch.inference_mode():
        for offset in range(0, len(names), 32):
            batch = [records[name]["caption0"] for name in names[offset:offset+32]]
            data = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
            hidden = model(**data).last_hidden_state
            mask = data["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            features.append(torch.nn.functional.normalize(pooled, dim=-1).numpy())
    return np.concatenate(features), {"load_seconds": load_seconds, "encode_seconds": perf_counter()-started}


def shuffle_added(targets, seed, n):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([61605, seed, n])))
    permutation = A["A"]["shuffled_indices"](rng, n-800)
    control = np.concatenate([targets[:800], targets[800:][permutation]])
    return control, permutation


def prefix_features(existing, addition, indices):
    return np.concatenate([existing, addition[indices]], axis=0)


def evaluate(data, names, ledger, output):
    source_text, source_mobile, train_y, gallery_text, gallery_mobile, q, target_unit, text, mobile = data
    indices = {name: idx for idx, name in enumerate(names)}
    models, ranks, controls, costs = {}, {}, [], []
    for budget in ledger["budgets"]:
        if budget == 800:
            continue
        for seed in SEEDS:
            chosen = ledger["orders"][str(seed)][:budget-800]
            ids = [indices[name] for name in chosen]
            x = prefix_features(source_mobile, mobile, ids)
            y = prefix_features(train_y, target_unit, ids)
            deranged, order = shuffle_added(y, seed, budget)
            if not np.array_equal(deranged[:800], y[:800]):
                raise ValueError("Shuffling altered original 800 targets")
            controls.append({"seed": seed, "pairs": budget, "kept_original": 800,
                             "permuted": len(order), "fixed_points": int(np.sum(order == np.arange(len(order)))),
                             "permutation_sha256": A["A"]["fingerprint"](order)})
            for method, labels, alpha in (("S", y, budget/800), ("S_FIXED", y, 1.0), ("S_SHUFFLED", deranged, budget/800)):
                tick = perf_counter()
                fit = A["ridge"](x, labels, alpha)
                costs.append({"arm": method, "student_pairs": budget, "draw": seed,
                              "alpha": alpha, "fit_seconds": perf_counter()-tick,
                              "incremental_caption_embeddings_used": 0, "head_bytes": sum(v.nbytes for v in fit)})
                models[budget, seed, method] = fit
                ranks[budget, seed, method] = A["rank"](q, A["apply_head"](gallery_mobile, fit))
            tick = perf_counter()
            direct = A["m4"](prefix_features(source_text, text, ids), x)
            costs.append({"arm": "D", "student_pairs": budget, "draw": seed, "alpha": "",
                          "fit_seconds": perf_counter()-tick, "incremental_caption_embeddings_used": budget-800,
                          "head_bytes": direct.y_mean.nbytes + direct.y_projection.nbytes})
            dq, dy = direct.project(gallery_text, gallery_mobile)
            ranks[budget, seed, "D"] = A["rank"](dq, dy)
    if controls:
        A["write_rows"](output / (OUT+"fit_cost.csv"), costs)
        A["write_json"](output / (OUT+"shuffled.json"), controls)
    return models, ranks


def decisions(groups, budgets):
    rng = np.random.Generator(np.random.PCG64(61604))
    draws = rng.integers(0, 200, size=(10000, 200))
    baseline = groups[800, R0, "S"]
    teacher = groups[800, R0, "T"]

    def summarize(delta):
        matrix = np.asarray(delta) / 5
        image = matrix.mean(axis=0)
        return {"delta": float(image.mean()), "ci95": np.percentile(image[draws].mean(axis=1), [2.5, 97.5]).tolist(),
                "per_draw_delta": dict(zip(map(str, SEEDS), map(float, matrix.mean(axis=1)), strict=True))}

    summaries = {}
    for n in budgets:
        if n == 800:
            continue
        diagnostics = {"S800": [baseline]*3, "T": [teacher]*3}
        diagnostics.update({arm: [groups[n, seed, arm] for seed in SEEDS] for arm in ("S_FIXED", "S_SHUFFLED", "D")})
        summaries[str(n)] = {f"S_minus_{arm}": summarize([groups[n, seed, "S"] - ref
                              for seed, ref in zip(SEEDS, reference, strict=True)]) for arm, reference in diagnostics.items()}
    result = {"contrasts": summaries, "bootstrap_seed": 61604, "bootstrap_draws": 10000,
              "conditioning": "fixed gallery and three fixed training draws"}
    if 3200 not in budgets:
        return {**result, "primary": "BLOCKED", "quality_vs_T": "UNEVALUATED"}
    s = summaries["3200"]["S_minus_S800"]
    low, high = s["ci95"]
    primary = "PASS" if s["delta"] >= .02 and low > 0 else "FAIL" if high < .02 else "INCONCLUSIVE"
    low, high = summaries["3200"]["S_minus_T"]["ci95"]
    quality = "PASS" if low > -.02 else "FAIL" if high < -.02 else "INCONCLUSIVE"
    return {**result, "primary": primary, "quality_vs_T": quality}


def standalone(args, gp, q, y, models, rankings):
    teacher_gallery = args.private / "teacher_gallery.npy"
    np.save(teacher_gallery, y)
    probes = {"dinov2_weights": str(args.dino / "model.safetensors"),
              "historical_teacher_cache": str(args.target_cache / "dinov2_image.npy"),
              "incremental_teacher_cache": str(args.private / "dinov2_additions.npy"),
              "teacher_gallery": str(teacher_gallery)}
    if not all(Path(p).is_file() for p in probes.values()):
        raise ValueError("Missing a live teacher asset required for isolation")
    evidence, timing, detail = {}, [], {}
    for seed in SEEDS:
        model = models[3200, seed, "S"]
        head = args.private / f"ridge_{seed}.npz"
        A["private_head"](head, model)
        with ExitStack() as stack:
            worker, metadata = A["child"](stack, {"mode": "S", "images": [str(path) for path in gp],
                              "checkpoint": str(args.mobile), "head": str(head), "probes": probes})
            reply = A["request"](worker, "warmup")
            gallery = np.asarray(reply["vectors"], dtype=np.float64)
            expected = rankings[3200, seed, "S"]
            if not np.array_equal(A["rank"](q, gallery), expected):
                raise ValueError(f"Isolated gallery changed historical stable ranks for draw {seed}")
            evidence[str(seed)] = {"identical_ranking": True, "ranking_sha256": A["A"]["fingerprint"](expected),
                                   "isolation": metadata["isolation"]}
            if seed == SEEDS[0]:
                timings = []
                for number in range(1, 4):
                    reply = A["request"](worker, "pass")
                    if not np.array_equal(np.asarray(reply["vectors"]), gallery):
                        raise ValueError("MobileNet gallery is unstable across timed replays")
                    timings.extend(reply["seconds"])
                    timing.extend({"pass": number, "image_ordinal": i, "seconds": t}
                                  for i, t in enumerate(reply["seconds"]))
                detail = {**metadata, "timed_draw": seed, "peak_rss_kib": reply["rss_kib"],
                          "deployed_bytes": sum(metadata["deployment"].values()),
                          "p50_seconds": float(np.percentile(timings, 50)), "p95_seconds": float(np.percentile(timings, 95))}
    return evidence, timing, detail


def run(args):
    args.output.mkdir(parents=True)
    args.private.mkdir(parents=True, mode=0o700)
    out = args.output
    started, cpu = perf_counter(), process_time()
    stage = "inputs"
    writer = A["write_json"]
    try:
        source, target, sp, gp, positives, ledger, evidence = inputs(args)
        writer(out / (OUT+"inputs.json"), evidence)
        stage = "historical_parity"
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        _, embed, _ = W["mobile"](args.mobile)
        ids = A["A"]["training_order"](R0, 800)
        source_mobile, gallery_mobile = (mobile_features(embed, paths, torch) for paths in ([sp[i] for i in ids], gp))
        source_text, source_image = (values[ids] for values in source)
        teacher, q, y, train_y, historical_ranks, parity = historical_parity(
            source_text, source_image, target, source_mobile, gallery_mobile, positives)
        A["write_rows"](out / (OUT+"parity.csv"), parity)
        if not parity_passes(parity):
            raise ValueError("Unresolved EXP016A historical parity mismatch")
        print("Exact EXP016A T, S and D metrics, groups and ranking fingerprints verified", flush=True)
        stage = "feature_encoding"
        records = ledger["selected"]
        names = sorted(records)
        cost = {"selection_unique_images": len(names), "historical_teacher_pairs": 800,
                "shared_text_projection_bytes": q.shape[1]*teacher.x_mean.size*8 + teacher.x_mean.nbytes}
        models, rankings = {}, {}
        if names:
            tick = perf_counter()
            mobile = mobile_features(embed, [Path(records[n]["path"]) for n in names], torch)
            cost["mobilenet_encode_seconds"] = perf_counter()-tick
            torch.set_num_threads(3)
            dino, cost["incremental_teacher"] = encode_teacher(args, names, records, torch)
            text, cost["direct_only_minilm"] = encode_text(args, names, records, torch)
            storage = {}
            for name, features in (("mobilenet", mobile.astype(np.float32)), ("dinov2", dino), ("minilm", text)):
                path = args.private / f"{name}_additions.npy"
                np.save(path, features, allow_pickle=False)
                storage[name] = {"bytes": path.stat().st_size, "sha256": H["file_hash"](path), "shape": list(features.shape)}
            cost["private_cache_arrays"] = storage
            target_unit = A["unit"]((dino.astype(np.float64) - teacher.y_mean) @ teacher.y_projection)
            stage = "scoring"
            models, rankings = evaluate((source_text, source_mobile, train_y, target[0], gallery_mobile, q,
                                        target_unit, text, mobile), names, ledger, out)
        for arm, ranks in historical_ranks.items():
            rankings[800, R0, arm] = ranks
        metrics, grouped, groups = [], [], {}
        for (budget, seed, method), ordering in sorted(rankings.items()):
            stats, group = L["summarize"](ordering, positives)
            key = {"pairs": budget, "draw": seed, "arm": method}
            metrics.append({**key, **stats, "target_fit_pairs": 0, "ranking_sha256": A["A"]["fingerprint"](ordering)})
            grouped.extend({**key, "image_ordinal": i, "hits_at_1": int(n)} for i,n in enumerate(group))
            groups[budget, seed, method] = group
        A["write_rows"](out / (OUT+"metrics.csv"), metrics)
        A["write_rows"](out / (OUT+"groups.csv"), grouped)
        result = decisions(groups, ledger["budgets"])
        stage = "standalone_inference"
        if 3200 in ledger["budgets"]:
            e, t, detail = standalone(args, gp, q, y, models, rankings)
            A["write_rows"](out / (OUT+"inference_timings.csv"), t)
            result["standalone"] = e
            cost["isolated_image_inference"] = detail
        writer(out / (OUT+"cost.json"), cost)
        writer(out / (OUT+"screen.json"), result)
        print(f"Primary {result['primary']}; quality versus T {result['quality_vs_T']}", flush=True)
    except Exception as error:
        writer(out / (OUT+"failure.json"), {"status": "BLOCKED" if isinstance(error, FileNotFoundError) else "INVALID",
                                           "stage": stage, "failure_type": type(error).__name__})
        raise
    finally:
        writer(out / (OUT+"environment.json"), {
            "base": BASE, "protocol": L["git"]("log", "-1", "--format=%H", "--", "protocols/016c_ridge_scaling.md").decode().strip(),
            "implementation": L["git"]("rev-parse", "HEAD").decode().strip(), "python": platform.python_version(),
            "system": platform.platform(), "cpu": A["A"]["cpu_description"](), "affinity": sorted(os.sched_getaffinity(0)),
            "versions": {name: version(name) for name in ("numpy", "scipy", "torch", "torchvision", "Pillow", "transformers", "threadpoolctl", "requests", "pytest")},
            "threadpools": threadpool_info(), "wall_seconds": perf_counter()-started,
            "controller_cpu_seconds": process_time()-cpu, "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for flag in ("source-cache", "target-cache", "source-assets", "target-assets", "mobile", "dino", "minilm",
                 "selection", "selection-summary", "output", "private"):
        p.add_argument(f"--{flag}", type=lambda value: Path(value).resolve(), required=True)
    with threadpool_limits(1):
        run(p.parse_args())
