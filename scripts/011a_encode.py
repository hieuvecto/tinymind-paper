"""Encode the locked COCO sample with matched pre-encoder spatial masks."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
region = run_path(str(ROOT / "scripts/009a_encode_regions.py"))
digest, read, write, save = (region[k] for k in ("digest", "read_json", "write_json", "save"))
mask = region["mask_pixels"]
BATCH = 16
WORKERS = ("dinov2", "clip", "minilm")


def common_clip_pixels(dino_pixels, dino, clip):
    """Apply CLIP normalization to the exact RGB crop seen by DINOv2."""
    def channels(value):
        return torch.as_tensor(value, dtype=dino_pixels.dtype).reshape(1, 3, 1, 1)

    dino_mean, dino_std = channels(dino.image_mean), channels(dino.image_std)
    clip_mean, clip_std = channels(clip.image_mean), channels(clip.image_std)
    rgb = dino_pixels * dino_std + dino_mean
    clip_pixels = (rgb - clip_mean) / clip_std
    if float((clip_pixels * clip_std + clip_mean - rgb).abs().max()) > 1e-6:
        raise ValueError("CLIP and DINOv2 crop pixels disagree")
    return clip_pixels


def clip_probe(model, pixels, ids):
    conv = model.vision_model.embeddings.patch_embedding
    if conv.kernel_size != (32, 32) or conv.stride != (32, 32) or conv(pixels[:1]).shape[-2:] != (7, 7):
        raise ValueError("Unexpected CLIP patch geometry")
    cases = []
    before = model.get_image_features(pixel_values=pixels)
    for q in range(4):
        y, x = region["spatial_slices"](q, 112)
        changed = pixels.clone()
        changed[:, :, y, x] += 1
        baseline, after = mask(pixels, q), mask(changed, q)
        out = model.get_image_features(pixel_values=baseline)
        out_changed = model.get_image_features(pixel_values=after)
        full_changed = model.get_image_features(pixel_values=changed)
        for i, ident in enumerate(ids):
            context_diff = region["max_diff"](out[i], out_changed[i])
            full_diff = region["max_diff"](before[i], full_changed[i])
            exact = torch.equal(baseline[i], after[i])
            if not exact or not context_diff <= 1e-7 or not full_diff > 1e-7:
                raise ValueError("CLIP hidden-pixel intervention failed")
            cases.append({"image_id": ident, "quadrant": q, "masked_pixels_bit_identical": exact,
                          "masked_embedding_max_change": context_diff, "unmasked_embedding_max_change": full_diff})
    return {"passed": True, "patch_grid": [7, 7], "patch_stride": 32, "crop": [224, 224],
            "mask_boundary_may_cross_patches": True, "cases": cases}


def worker(args):
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, CLIPModel
    from torch.nn.functional import normalize

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    name = args.worker
    start = perf_counter()
    sources = read(ROOT / "manifests/006a_model_manifest.json")
    record = sources[name]
    folder = args.minilm if name == "minilm" else args.flickr / "models" / name
    for item in record["files"]:
        if item["path"] != "pytorch_model.bin":
            region["verify_file"](folder / item["path"], item)
    weights = folder / "model.safetensors"
    if name == "clip":
        region["verify_file"](weights, record["conversion"]["target"])
    dataset = read(args.inputs / "011a_dataset.json")
    index_path, private_path = args.inputs / "011a_index.json", args.assets / "selected_private.json"
    if digest(index_path) != dataset["index_sha256"] or digest(private_path) != dataset["private_selection_sha256"]:
        raise ValueError("COCO selection changed")
    index, private = read(index_path), read(private_path)
    if tuple(r["split"] for r in index) != ("train",) * 256 + ("val",) * 200:
        raise ValueError("Unexpected frozen split")
    tick = perf_counter()
    cls = CLIPModel if name == "clip" else AutoModel
    model = cls.from_pretrained(folder, use_safetensors=True, local_files_only=True).to("cpu").eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True) if name != "dinov2" else None
    dino_proc = clip_proc = None
    if name != "minilm":
        dino_dir = args.flickr / "models/dinov2"
        proc_record = next(r for r in sources["dinov2"]["files"] if r["path"] == "preprocessor_config.json")
        region["verify_file"](dino_dir / "preprocessor_config.json", proc_record)
        dino_proc = AutoImageProcessor.from_pretrained(dino_dir, use_fast=False, local_files_only=True)
    if name == "clip":
        clip_proc = AutoImageProcessor.from_pretrained(folder, use_fast=False, local_files_only=True)
    load_seconds = perf_counter() - tick
    timings, counts, arrays = defaultdict(float), defaultdict(int), {}

    def guard():
        if perf_counter() >= args.deadline:
            raise TimeoutError("Encoding budget exhausted")

    def clocked(label, function, count=0):
        guard()
        tick = perf_counter()
        result = function()
        timings[label] += perf_counter() - tick
        counts[label] += count
        return result

    with torch.inference_mode():
        if name == "dinov2":
            train_pixels, _ = clocked("train_jpeg_verify_and_crop",
                                      lambda: region["verified_images"](index[:256], args.assets, dino_proc), 256)
            val_pixels, _ = clocked("val_jpeg_verify_and_crop",
                                    lambda: region["verified_images"](index[256:], args.assets, dino_proc), 200)
            pixels = torch.cat((train_pixels, val_pixels))
            del train_pixels, val_pixels
            clocked("intervention", lambda: region["verify_intervention"](model, pixels, index, args.output), 16)
            visible = np.empty((456, 4, 384), np.float32)
            boundary = np.empty_like(visible)
            isolated = np.empty((256, 4, 384), np.float32)
            for offset in range(0, len(index), BATCH):
                batch = pixels[offset:offset + BATCH]
                stage = "train" if offset < 256 else "val"
                for q in range(4):
                    hidden, keep, border = region["quadrant_indices"](q)
                    tokens = clocked(f"{stage}_masked_image_forward", lambda: region["context_tokens"](model, batch, q), len(batch))
                    pooled = clocked(f"{stage}_masked_pooling",
                                     lambda: (tokens[:, keep].mean(1).numpy(), tokens[:, border].mean(1).numpy()))
                    visible[offset:offset+len(batch), q], boundary[offset:offset+len(batch), q] = pooled
                    if stage == "train":
                        teacher = clocked("train_isolated_image_forward",
                                          lambda: region["patch_tokens"](model, mask(batch, q, isolate=True)), len(batch))
                        isolated[offset:offset+len(batch), q] = teacher[:, hidden].mean(1).numpy()
                if offset % 64 == 0:
                    print(f"DINOv2 processed {offset+len(batch)}/456 images", flush=True)
            arrays.update(context=visible, boundary=boundary, train_isolated=isolated)
        elif name == "clip":
            probes = [index[i] for i in region["PROBE_ROWS"]]
            probe_pixels, _ = clocked("probe_jpeg_verify_and_crop",
                                      lambda: region["verified_images"](probes, args.assets, dino_proc), len(probes))
            pixels, _ = clocked("val_jpeg_verify_and_crop",
                                lambda: region["verified_images"](index[256:], args.assets, dino_proc), 200)
            pixels = clocked("val_common_crop_normalization", lambda: common_clip_pixels(pixels, dino_proc, clip_proc))
            diagnostic = common_clip_pixels(probe_pixels, dino_proc, clip_proc)
            cases = clocked("intervention", lambda: clip_probe(model, diagnostic, [r["coco_image_id"] for r in probes]), 16)
            write(args.output / "011a_clip_intervention.json", cases)
            masked = np.empty((200, 4, 512), np.float32)
            full = np.empty((200, 512), np.float32)
            for offset in range(0, 200, BATCH):
                batch = pixels[offset:offset+BATCH]
                for q in range(4):
                    values = clocked("val_masked_image_forward", lambda: model.get_image_features(pixel_values=mask(batch, q)), len(batch))
                    masked[offset:offset+len(batch), q] = normalize(values, dim=-1).numpy()
                values = clocked("val_unmasked_reference_forward", lambda: model.get_image_features(pixel_values=batch), len(batch))
                full[offset:offset+len(batch)] = normalize(values, dim=-1).numpy()
            arrays.update(clip_masked=masked, clip_full=full)
        if tok is not None:
            rows = private if name == "minilm" else private[256:]
            texts = [caption for row in rows for caption in row["captions"]]
            values = []
            max_len = tok.model_max_length if name == "clip" else record["max_tokens"]
            for offset in range(0, len(texts), 64):
                stage = "train" if name == "minilm" and offset < 1280 else "val"
                batch = texts[offset:offset+64]
                tokens = clocked(f"{stage}_text_tokenize", lambda: tok(batch, truncation=True, max_length=max_len,
                                                                       padding=True, return_tensors="pt"), len(batch))

                def text_features():
                    if name == "clip":
                        return model.get_text_features(**tokens)
                    states = model(**tokens).last_hidden_state
                    pad = tokens["attention_mask"].unsqueeze(-1)
                    return (states * pad).sum(1) / pad.sum(1)

                result = clocked(f"{stage}_text_forward", text_features, len(batch))
                values.append(normalize(result, dim=-1).numpy())
            arrays[name + "_text"] = np.concatenate(values)
    tick = perf_counter()
    files = {}
    for filename, array in arrays.items():
        if not np.isfinite(array).all() or np.any(np.linalg.norm(array, axis=-1) <= 0):
            raise ValueError(f"Invalid encoder output: {filename}")
        files[filename] = save(args.output / f"{filename}.npy", array)
    write(args.output / f"011a_{name}_cost.json", {
        "repository": record["repository"], "revision": record["revision"], "weight_bytes": weights.stat().st_size,
        "model_asset_bytes": sum(item["bytes"] for item in record["files"] if item["path"] != "pytorch_model.bin")
        + (weights.stat().st_size if name == "clip" else 0),
        "model_load_seconds": load_seconds, "stage_seconds": dict(timings), "stage_counts": dict(counts),
        "cache_write_seconds": perf_counter() - tick, "worker_wall_seconds": perf_counter() - start,
        "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss, "arrays": files,
    })
    print(f"{name} encoded {list(arrays)}", flush=True)


def main(args):
    args.output.mkdir(parents=True)
    tick = perf_counter()
    for name in WORKERS:
        command = [sys.executable, str(ROOT / "scripts/006a_offline.py"), __file__, "--worker", name,
                   "--deadline", str(tick + 1120)]
        for label in ("assets", "flickr", "minilm", "inputs", "output"):
            command.extend(["--" + label, str(getattr(args, label))])
        subprocess.run(command, check=True, timeout=max(1, tick + 1120 - perf_counter()))
    workers = {name: read(args.output / f"011a_{name}_cost.json") for name in WORKERS}
    arrays = {key: value for record in workers.values() for key, value in record["arrays"].items()}
    write(args.output / "011a_cache_manifest.json", {
        "index_sha256": digest(args.inputs / "011a_index.json"), "dataset_sha256": digest(args.inputs / "011a_dataset.json"),
        "model_manifest_sha256": digest(ROOT / "manifests/006a_model_manifest.json"), "arrays": arrays,
        "dinov2_intervention_sha256": digest(args.output / "009a_intervention.json"),
        "clip_intervention_sha256": digest(args.output / "011a_clip_intervention.json"),
        "encoding_wall_seconds": perf_counter() - tick, "workers": workers,
        "array_bytes": sum(record["bytes"] for record in arrays.values()), "cpu_threads": 2,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("assets", "flickr", "minilm", "inputs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--worker", choices=WORKERS)
    parser.add_argument("--deadline", type=float)
    opts = parser.parse_args()
    worker(opts) if opts.worker else main(opts)
