"""EXP015B parity, frozen holdout encoding, and paired retrieval confirmation."""
from argparse import ArgumentParser
import csv
from importlib.metadata import version
from pathlib import Path
import platform
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
import subprocess
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BASE = "revision-withheld"
PROTOCOL = "revision-withheld"
A = run_path(str(ROOT / "experiments/015a_shared_latent_subspace.py"))
CACHE = run_path(str(ROOT / "scripts/006a_encode.py"))
SEEDS = A["SEEDS"]
DIM, N = 32, 800
read, write, digest = (CACHE[k] for k in ("read_json", "write_json", "digest"))
METHODS = ("M1", "M4", "shuffled_pls", "M3", "M2")
METRICS = A["METRICS"]


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def archive_check(name):
    current = ROOT / name
    if current.read_bytes() != git("show", f"{BASE}:{name}"):
        raise ValueError(f"Historical asset differs from its pinned revision: {name}")
    return current


def frozen_rows(revision):
    prefix = "manifests/015b_"
    paths = [f"{prefix}{name}" for name in ("index.json", "rejections.jsonl", "selection_manifest.json")]
    for name in paths:
        if (ROOT / name).read_bytes() != git("show", f"{revision}:{name}"):
            raise ValueError("Frozen ledger inputs differ from the committed snapshot")
    if git("merge-base", PROTOCOL, revision).decode().strip() != PROTOCOL:
        raise ValueError("Ledger predates protocol")
    index = read(ROOT / paths[0])
    info = read(ROOT / paths[2])
    if (info["status"] != "FROZEN" or not 500 <= len(index) == info["accepted"] <= 1000
            or (len(index) < 1000 and not info["stop_or_reduced_quota_reason"])
            or info["seed"] != 151501 or info["index_sha256"] != digest(ROOT / paths[0])
            or info["rejections_sha256"] != digest(ROOT / paths[1])):
        raise ValueError("Invalid selection lock or holdout size")
    for key in ("coco_image_id", "flickr_photo_id", "decoded_rgb_sha256"):
        if len({row[key] for row in index}) != len(index):
            raise ValueError(f"Duplicate accepted {key}")
    image_ids = [row["coco_image_id"] for row in index]
    caption_ids = [i for row in index for i in row["caption_ids"]]
    if (image_ids != sorted(image_ids) or len(set(caption_ids)) != 5 * len(index)
            or any(row["split"] != "val" or len(row["caption_ids"]) != 5 or len(row["caption_classes"]) != 5
                   for row in index)):
        raise ValueError("Invalid holdout ordering, cohort or caption membership")
    return index, info


def checked_cache(args):
    transfer = run_path(str(ROOT / "experiments/008a_coco_transfer.py"))
    evidence = {}
    A["verify_inputs"]("006a", args.source_cache, evidence)
    _, source, _ = transfer["old"]["load_cache"](args.source_cache)
    return transfer, source, evidence


def fitted(method, source, seed, lam=None):
    pairs = A["training_order"](seed, N)
    x, y = source["minilm_text"][5 * pairs], source["dinov2_image"][pairs]
    partners = None
    if method == "shuffled_pls":
        partners = A["shuffled_indices"](A["rng_for"](seed, N, DIM, 3, 2), N)
        y = y[partners]
    model, diagnostics = A["fit"]("M4" if partners is not None else method, A["view"](x), A["view"](y),
                                   x, y, seed, N, DIM, 3, lam)
    if partners is not None:
        diagnostics.update(shuffle_fixed_points=int(np.sum(partners == np.arange(N))),
                           shuffle_sha256=A["fingerprint"](partners))
    return model, diagnostics


def parity(args):
    args.output.mkdir()
    log = A["Log"](args.output / "015b_parity.csv")
    with threadpool_limits(1):
        transfer, source, evidence = checked_cache(args)
        A["verify_inputs"]("008a", args.old_target, evidence)
        index, target, _ = transfer["load_target"](args.old_target)
        truth = transfer["old"]["relevance"](np.array([row["caption_classes"] for row in index[256:]]))
        archive = archive_check("results/015a_metrics.csv")
        with archive.open(newline="") as stream:
            expected = {(row["method"], int(row["seed"])): row for row in csv.DictReader(stream)
                        if row["method"] in ("M1", "M4") and row["pairs"] == "800" and row["dimension"] == "32"}
        if len(expected) != 6:
            raise ValueError("Archived EXP015A 800/32 rows missing")
        error = 0.
        for method in ("M1", "M4"):
            for seed in SEEDS:
                model, _ = fitted(method, source, seed)
                projection = model.project(target["minilm_text"][1280:], target["dinov2_image"][256:])
                values, _ = A["retrieval"](transfer["old"], *projection, truth)
                for key in METRICS:
                    reference = float(expected[method, seed][key])
                    delta = abs(values[key] - reference)
                    error = max(error, delta)
                    log.add(dict(method=method, seed=seed, metric=key, archived=reference,
                                 observed=values[key], absolute_error=delta))
    write(args.output / "015b_parity.json", dict(status="PASS" if error <= 1e-12 else "INVALID",
          rows=36, max_absolute_error=error, historical_csv_sha256=digest(archive), inputs=evidence,
          metrics_sha256=digest(args.output / "015b_parity.csv")))
    print(f"Historical parity max error: {error:.17g}", flush=True)
    if error > 1e-12:
        raise ValueError("Historical parity failed")


def require_parity(path):
    data = read(path / "015b_parity.json")
    if (data["status"] != "PASS" or data["max_absolute_error"] > 1e-12 or data["rows"] != 36
            or data["metrics_sha256"] != digest(path / "015b_parity.csv")
            or data["historical_csv_sha256"] != digest(archive_check("results/015a_metrics.csv"))):
        raise ValueError("Historical parity has not passed for this run")
    return data


def encode(args):
    import torch
    from PIL import Image
    from torch.nn.functional import normalize
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    require_parity(args.parity)
    index, freeze = frozen_rows(args.freeze)
    private = args.assets / "selected_private.json"
    if digest(private) != freeze["private_selection_sha256"]:
        raise ValueError("Private caption mapping changed after freeze")
    selected = read(private)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.output.mkdir()
    assets = archive_check("manifests/006a_model_manifest.json")
    record = read(assets)
    start = perf_counter()
    meta = {}
    for name, directory in (("dinov2_image", args.dinov2), ("minilm_text", args.minilm)):
        since = perf_counter()
        model_name, batch, _, dim = CACHE["SPECS"][name]
        spec = record[model_name]
        for file in spec["files"]:
            if file["path"] != "pytorch_model.bin":
                CACHE["verify_file"](directory / file["path"], file)
        is_text = name == "minilm_text"
        if is_text:
            items = []
            for row, raw in zip(index, selected, strict=True):
                if len(raw["captions"]) != 5 or len(row["caption_ids"]) != 5:
                    raise ValueError("Mismatched caption count")
                items.extend(raw["captions"])
            processor = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        else:
            items = []
            for row, raw in zip(index, selected, strict=True):
                file = args.assets / raw["image_path"]
                if digest(file) != row["file_sha256"]:
                    raise ValueError("Frozen holdout JPEG changed")
                items.append(file)
            processor = AutoImageProcessor.from_pretrained(directory, use_fast=False, local_files_only=True)
        model = AutoModel.from_pretrained(directory, use_safetensors=True, local_files_only=True)
        model = model.to("cpu").eval().requires_grad_(False)
        setup = perf_counter() - since
        seconds = perf_counter()
        vectors = np.empty((len(items), dim), dtype=np.float32)
        if len(items) != len(index) * (5 if is_text else 1):
            raise ValueError("Unexpected frozen encoder row count")
        with torch.inference_mode():
            for offset in range(0, len(vectors), batch):
                chunk = items[offset:offset + batch]
                if is_text:
                    inputs = processor(chunk, truncation=True, max_length=spec["max_tokens"], padding=True,
                                       return_tensors="pt")
                    hidden = model(**inputs).last_hidden_state
                    mask = inputs["attention_mask"].unsqueeze(-1)
                    values = normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
                else:
                    images = []
                    for file in chunk:
                        with Image.open(file) as image:
                            images.append(image.convert("RGB"))
                    pixels = processor(images=images, return_tensors="pt")
                    values = model(**pixels).last_hidden_state[:, 0]
                vectors[offset:offset + len(chunk)] = values.numpy()
        if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Invalid encoded values")
        path = args.output / f"{name}.npy"
        with path.open("xb") as stream:
            np.save(stream, vectors, allow_pickle=False)
        meta[name] = dict(sha256=digest(path), bytes=path.stat().st_size, shape=list(vectors.shape),
                          dtype="float32", setup_seconds=setup, embedding_seconds=perf_counter()-seconds)
        del model, vectors
        print(f"{name} encoded: {len(items)} rows, {meta[name]['embedding_seconds']:.2f}s", flush=True)
    write(args.output / "015b_cache_manifest.json", dict(arrays=meta, freeze=args.freeze, index_sha256=freeze["index_sha256"],
          model_manifest_sha256=digest(assets), threads=2, wall_seconds=perf_counter()-start,
          cpu_seconds=getrusage(RUSAGE_SELF).ru_utime+getrusage(RUSAGE_SELF).ru_stime,
          peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss))


def inference(groups, chance):
    stacked = {name: np.stack([groups[name][seed] for seed in SEEDS]) for name in METHODS}
    count = stacked["M1"].shape[1]
    generator = np.random.default_rng(151531)
    draws = generator.integers(count, size=(10_000, count))

    def contrast(left, right):
        delta = stacked[left] - (stacked[right] if right in stacked else chance)
        per_image = delta.mean(0)
        interval = np.percentile(per_image[draws].mean(1), (2.5, 97.5))
        return dict(delta=float(per_image.mean()), ci95=list(map(float, interval)),
                    per_seed=dict(zip(map(str, SEEDS), map(float, delta.mean(1)), strict=True)))

    primary = contrast("M4", "M1")
    means = {method: float(v.mean()) for method, v in stacked.items()}
    flagged = means["shuffled_pls"] >= chance + .02 or means["shuffled_pls"] >= means["M4"]
    return dict(status=A["decision"](primary["delta"], *primary["ci95"]), primary=primary, means=means,
                held_out_images=count, bootstrap_resamples=10_000, bootstrap_seed=151531,
                inference="conditional on the fixed gallery and fixed source fits",
                negative_control=dict(flagged=flagged, integrity_check="Verified bijections and source-only fitting",
                                      analytic_chance=chance,
                                      versus_chance=contrast("shuffled_pls", "analytic_chance"),
                                      versus_paired_PLS=contrast("shuffled_pls", "M4")),
                secondary={method: contrast(method, "M1") for method in ("M2", "M3")})


def run_score(args):
    args.output.mkdir()
    metrics = A["Log"](args.output / "015b_metrics.csv")
    clustered = A["Log"](args.output / "015b_groups.csv")
    t0 = perf_counter()
    try:
        parity_data = require_parity(args.parity)
        index, lock = frozen_rows(args.freeze)
        encoder = read(args.cache / "015b_cache_manifest.json")
        if encoder["index_sha256"] != lock["index_sha256"] or encoder["freeze"] != args.freeze:
            raise ValueError("Numerical cache is not bound to the exact freeze")
        arrays = {}
        for name, rows in (("dinov2_image", len(index)), ("minilm_text", 5 * len(index))):
            path = args.cache / f"{name}.npy"
            if digest(path) != encoder["arrays"][name]["sha256"]:
                raise ValueError("Encoder cache checksum failed")
            value = np.load(path, allow_pickle=False)
            if value.shape != (rows, 384) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError("Invalid cache shape, dtype or numbers")
            arrays[name] = value
        choices = read(archive_check("results/015a_selection.json"))["choices"]
        reg = {(row["method"], row["seed"]): row["regularization"]
               for row in choices if row["pairs"] == N and row["dimension"] == DIM}
        with threadpool_limits(1):
            transfer, source, _ = checked_cache(args)
            helpers = transfer["old"]
            positives = helpers["relevance"](np.array([row["caption_classes"] for row in index]))
            chance = float(positives.sum(1).mean() / len(index))
            groups = {m: {} for m in METHODS}
            for method in METHODS:
                for seed in SEEDS:
                    t = perf_counter()
                    lam = reg[method, seed] if method in ("M2", "M3") else None
                    model, diag = fitted(method, source, seed, lam)
                    if method == "shuffled_pls":
                        check = A["shuffled_indices"](A["rng_for"](seed, N, DIM, 3, 2), N)
                        if diag["shuffle_fixed_points"] != 0 or diag["shuffle_sha256"] != A["fingerprint"](check):
                            raise ValueError("Shuffled-pair integrity check failed")
                    fit_time = perf_counter() - t
                    t = perf_counter()
                    projection = model.project(arrays["minilm_text"], arrays["dinov2_image"])
                    projection_time = perf_counter() - t
                    t = perf_counter()
                    summary, values = A["retrieval"](helpers, *projection, positives)
                    score_time = perf_counter() - t
                    counts = values[:, 0].reshape(-1, 5).sum(1).astype(int)
                    groups[method][seed] = counts / 5
                    metrics.add(dict(method=method, seed=seed, source_pairs=N, dimension=DIM, target_fit_pairs=0,
                                     regularization=lam, queries=5*len(index), gallery=len(index), **summary,
                                     **diag, **model.storage(), fit_seconds=fit_time,
                                     projection_seconds=projection_time, scoring_seconds=score_time,
                                     peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss))
                    for ordinal, hits in enumerate(counts):
                        clustered.add(dict(method=method, seed=seed, gallery_image_ordinal=ordinal,
                                           captions=5, hits_at_1=int(hits)))
                    print(method, seed, f"R@1={summary['recall_at_1']:.6f}", flush=True)
        result = inference(groups, chance)
        result.update(historical_parity=parity_data["status"], parity_max_absolute_error=parity_data["max_absolute_error"],
                      holdout_freeze=args.freeze, index_sha256=lock["index_sha256"])
        write(args.output / "015b_screen.json", result)
    except Exception as error:
        write(args.output / "015b_screen.json", {"status": "INVALID", "reason": str(error)})
        raise
    finally:
        usage = getrusage(RUSAGE_SELF)
        write(args.output / "015b_environment.json", dict(
            git_commit=git("rev-parse", "HEAD").decode().strip(), protocol_commit=PROTOCOL, base=BASE,
            platform=platform.platform(), python=platform.python_version(),
            cpu=next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name")),
            packages={k: version(k) for k in ("numpy", "torch", "transformers", "scipy", "Pillow")},
            wall_seconds=perf_counter()-t0, cpu_seconds=usage.ru_utime+usage.ru_stime,
            peak_rss_kib=usage.ru_maxrss, threads=1))
    print(f"Primary decision: {result['status']}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode, fields, function in [
        ("parity", ("source_cache", "old_target", "output"), parity),
        ("encode", ("assets", "dinov2", "minilm", "parity", "output"), encode),
        ("score", ("source_cache", "cache", "parity", "output"), run_score),
    ]:
        command = sub.add_parser(mode)
        for field in fields:
            command.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
        if mode != "parity":
            command.add_argument("--freeze", required=True)
        command.set_defaults(function=function)
    args = parser.parse_args()
    args.function(args)
