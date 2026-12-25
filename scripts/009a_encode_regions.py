"""Cache pre-attention-masked DINOv2 context and frozen regional targets."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
import struct
from time import perf_counter

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
prior = run_path(str(ROOT / "scripts/006a_encode.py"))
digest, read_json, write_json, verify_file = (prior[k] for k in ("digest", "read_json", "write_json", "verify_file"))
SOURCE_CACHE = ROOT / "cache/008a"
SOURCE_INDEX_SHA = "98b5576d31c9b1fbf44f408e48d0be1e12f793af88b1f26b5d5d2054bcede22e"
SOURCE_MANIFEST_SHA = "361de6b40cdaec4932ac5c258202da7411a8f0da5079bc877ef80cd7d5d432e5"
MODEL_MANIFEST_SHA = "8f2b776c61b48a49c83d9355ad88a4dd42cf3e03751a05033ac298913d54326e"
DATASET_MANIFEST_SHA = "b5a16061a7cdbd1b87ece69395bda47b6d24d745830b974907b2fd1904977859"
REGIONS = ("top_left", "top_right", "bottom_left", "bottom_right")
PROBE_ROWS = (0, 63, 127, 255)
BATCH = 16
BUDGET = 1200
ENCODE_BUDGET = 990


def spatial_slices(quadrant, scale):
    if quadrant not in range(4):
        raise ValueError("Quadrant must be between 0 and 3")
    row, col = divmod(quadrant, 2)
    return slice(row * scale, (row + 1) * scale), slice(col * scale, (col + 1) * scale)


def quadrant_indices(quadrant):
    hidden = np.zeros((16, 16), dtype=bool)
    hidden[spatial_slices(quadrant, 8)] = True
    boundary = np.zeros_like(hidden)
    boundary[1:] |= hidden[:-1]
    boundary[:-1] |= hidden[1:]
    boundary[:, 1:] |= hidden[:, :-1]
    boundary[:, :-1] |= hidden[:, 1:]
    return tuple(np.flatnonzero(mask) for mask in (hidden, ~hidden, boundary & ~hidden))


def mask_pixels(pixels, quadrant, isolate=False):
    rows, cols = spatial_slices(quadrant, 112)
    if isolate:
        output = torch.zeros_like(pixels)
        output[:, :, rows, cols] = pixels[:, :, rows, cols]
    else:
        output = pixels.clone()
        output[:, :, rows, cols] = 0.
    return output


def patch_tokens(model, pixels):
    if pixels.shape[1:] != (3, 224, 224) or pixels.dtype != torch.float32:
        raise ValueError("The pinned processor must output float32 RGB 224×224 tensors")
    count = getattr(model.config, "num_register_tokens", 0)
    output = model(pixel_values=pixels).last_hidden_state
    if output.shape != (len(pixels), 1 + count + 256, 384) or not torch.isfinite(output).all():
        raise ValueError("Unexpected final DINOv2 token shape or values")
    return output[:, 1 + count:]


def context_tokens(model, pixels, quadrant):
    return patch_tokens(model, mask_pixels(pixels, quadrant))


def check_grid(model, pixels):
    projection = model.embeddings.patch_embeddings.projection
    if (model.config.patch_size != 14 or projection.kernel_size != (14, 14)
            or projection.stride != (14, 14) or projection.padding != (0, 0)):
        raise ValueError("Unexpected DINOv2 patch geometry")
    grid = projection(pixels)
    if grid.shape != (len(pixels), 384, 16, 16):
        raise ValueError("Unexpected DINOv2 convolution output")
    ordered = torch.stack([grid[:, :, y, x] for y in range(16) for x in range(16)], dim=1)
    from_encoder = model.embeddings.patch_embeddings(pixels)
    if not torch.equal(ordered, from_encoder):
        raise ValueError("DINOv2 patch sequence does not match row-major convolution order")


def verified_index():
    files = {
        ROOT / "manifests/006a_model_manifest.json": MODEL_MANIFEST_SHA,
        ROOT / "manifests/008a_dataset.json": DATASET_MANIFEST_SHA,
        SOURCE_CACHE / "008a_cache_manifest.json": SOURCE_MANIFEST_SHA,
        SOURCE_CACHE / "008a_index.json": SOURCE_INDEX_SHA,
    }
    if any(digest(path) != sha for path, sha in files.items()):
        raise ValueError("EXP006A/008A pinned provenance differs")
    model_manifest = read_json(ROOT / "manifests/006a_model_manifest.json")
    cache_manifest = read_json(SOURCE_CACHE / "008a_cache_manifest.json")
    minilm = cache_manifest["arrays"]["minilm_text"]
    verify_file(SOURCE_CACHE / "minilm_text.npy", minilm)
    if (minilm["index_sha256"] != SOURCE_INDEX_SHA or minilm["shape"] != [2280, 384]
            or cache_manifest["historical_model_manifest_sha256"] != MODEL_MANIFEST_SHA):
        raise ValueError("MiniLM caption cache metadata does not match its provenance")
    index = read_json(SOURCE_CACHE / "008a_index.json")
    if tuple(row["split"] for row in index) != ("train",) * 256 + ("val",) * 200:
        raise ValueError("Unexpected source split or order")
    return index, model_manifest, minilm


def verified_images(records, assets, processor):
    output = torch.empty((len(records), 3, 224, 224), dtype=torch.float32)
    checked = 0
    for start in range(0, len(records), BATCH):
        photos = []
        for row in records[start:start + BATCH]:
            path = assets / "images" / row["split"] / f"{row['coco_image_id']:012d}.jpg"
            if digest(path) != row["file_sha256"]:
                raise ValueError(f"COCO JPEG mismatch for {row['coco_image_id']}")
            with Image.open(path) as image:
                rgb = image.convert("RGB")
            pixel_sha = sha256(struct.pack("<II", *rgb.size) + rgb.tobytes()).hexdigest()
            if pixel_sha != row["decoded_rgb_sha256"]:
                raise ValueError(f"COCO RGB mismatch for {row['coco_image_id']}")
            photos.append(rgb)
            checked += path.stat().st_size
        inputs = processor(images=photos, return_tensors="pt").pixel_values
        if inputs.shape != (len(photos), 3, 224, 224) or inputs.dtype != output.dtype or not torch.isfinite(inputs).all():
            raise ValueError("Pinned image preprocess disagrees with 224×224 float32 protocol")
        output[start:start + len(photos)] = inputs
    return output, checked


def max_diff(a, b):
    return (a - b).abs().max().item()


def verify_intervention(model, pixels, index, output):
    probe = pixels[list(PROBE_ROWS)]
    check_grid(model, probe[:1])
    full = patch_tokens(model, probe)
    results, passing = [], True
    for quadrant in range(4):
        rows, cols = spatial_slices(quadrant, 112)
        changed = probe.clone()
        changed[:, :, rows, cols] += 1
        before, after = mask_pixels(probe, quadrant), mask_pixels(changed, quadrant)
        patched_before, patched_after = context_tokens(model, probe, quadrant), context_tokens(model, changed, quadrant)
        changed_teacher = patch_tokens(model, changed)
        hidden, visible, _ = quadrant_indices(quadrant)
        for i, offset in enumerate(PROBE_ROWS):
            matched = torch.equal(before[i], after[i])
            pixel_delta = max_diff(before[i], after[i])
            token_delta = max_diff(patched_before[i], patched_after[i])
            pool_delta = max_diff(patched_before[i][visible].mean(dim=0), patched_after[i][visible].mean(dim=0))
            teacher_delta = max_diff(full[i][hidden].mean(dim=0), changed_teacher[i][hidden].mean(dim=0))
            expected_change = max_diff(probe[i], changed[i]) > 0.
            ok = matched and expected_change and token_delta <= 1e-7 and pool_delta <= 1e-7 and teacher_delta > 1e-7
            passing &= ok
            results.append({
                "train_row": offset, "coco_image_id": index[offset]["coco_image_id"], "quadrant": quadrant,
                "masked_tensors_bit_identical": matched, "masked_pixel_max_abs_diff": pixel_delta,
                "context_tokens_max_abs_diff": token_delta, "pooled_context_max_abs_diff": pool_delta,
                "full_teacher_target_max_abs_diff": teacher_delta, "passed": ok,
                "masked_original_sha256": sha256(before[i].numpy().tobytes()).hexdigest(),
                "masked_altered_sha256": sha256(after[i].numpy().tobytes()).hexdigest(),
            })
    write_json(output / "009a_intervention.json", {
        "grid": [16, 16], "patch_stride": [14, 14], "input_shape": [3, 224, 224],
        "teacher_difference_min_exclusive": 1e-7, "context_difference_max": 1e-7,
        "changed_normalized_hidden_pixels_by": 1., "passed": passing, "cases": results,
        "forwards": {"teacher_image_views": 20, "masked_image_views": 32, "patch_grid_only_views": 1},
    })
    if not passing:
        raise ValueError("Hidden-pixel intervention failed; predictors must not run")
    print("All 16 hidden-pixel interventions passed; every unmasked teacher target changed.", flush=True)


def save(path, array):
    with path.open("xb") as stream:
        np.save(stream, array, allow_pickle=False)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": digest(path),
            "shape": list(array.shape), "dtype": str(array.dtype)}


def run(assets, weights, output):
    from transformers import AutoImageProcessor, AutoModel

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True)
    start = perf_counter()
    index, models, caption = verified_index()
    for item in models["dinov2"]["files"]:
        verify_file(weights / item["path"], item)
    tick = perf_counter()
    model = AutoModel.from_pretrained(weights, local_files_only=True, use_safetensors=True)
    model = model.to("cpu").eval().requires_grad_(False)
    processor = AutoImageProcessor.from_pretrained(weights, use_fast=False, local_files_only=True)
    model_seconds = perf_counter() - tick
    tick = perf_counter()
    pixels, verified_image_bytes = verified_images(index, assets, processor)
    preprocessing = perf_counter() - tick
    tick = perf_counter()
    with torch.inference_mode():
        verify_intervention(model, pixels, index, output)
    probe_seconds = perf_counter() - tick
    shape = (len(index), 4, 384)
    cache = {name: np.empty(shape, dtype=np.float32) for name in ("context", "target", "boundary")}
    times = {"teacher": 0., "context": 0., "isolated": 0.}
    batches = {"teacher": 0, "context": 0, "isolated": 0}
    views = {"teacher": 0, "context": 0, "isolated": 0}
    complete, isolated_rows = 0, 0
    # Archive only complete image groups if the prospective encoding allocation is exhausted.
    with torch.inference_mode():
        for offset in range(0, len(index), BATCH):
            if perf_counter() - start >= ENCODE_BUDGET:
                break
            block = pixels[offset:offset + BATCH]
            tick = perf_counter()
            full = patch_tokens(model, block)
            for quadrant in range(4):
                hidden, _, _ = quadrant_indices(quadrant)
                cache["target"][offset:offset + len(block), quadrant] = full[:, hidden].mean(dim=1).numpy()
            views["teacher"] += len(block)
            batches["teacher"] += 1
            times["teacher"] += perf_counter() - tick
            for quadrant in range(4):
                _, visible, boundary = quadrant_indices(quadrant)
                tick = perf_counter()
                masked = context_tokens(model, block, quadrant)
                cache["context"][offset:offset + len(block), quadrant] = masked[:, visible].mean(dim=1).numpy()
                cache["boundary"][offset:offset + len(block), quadrant] = masked[:, boundary].mean(dim=1).numpy()
                views["context"] += len(block)
                batches["context"] += 1
                times["context"] += perf_counter() - tick
            complete += len(block)
            if complete % 64 == 0 or complete == len(index):
                print(f"Cached full targets and masked contexts for {complete}/{len(index)} images", flush=True)
        if complete == len(index):
            isolated = np.empty(shape, dtype=np.float32)
            for offset in range(0, len(index), BATCH):
                if perf_counter() - start >= ENCODE_BUDGET:
                    break
                block = pixels[offset:offset + BATCH]
                for quadrant in range(4):
                    tick = perf_counter()
                    hidden, _, _ = quadrant_indices(quadrant)
                    patch = patch_tokens(model, mask_pixels(block, quadrant, isolate=True))
                    isolated[offset:offset + len(block), quadrant] = patch[:, hidden].mean(dim=1).numpy()
                    views["isolated"] += len(block)
                    batches["isolated"] += 1
                    times["isolated"] += perf_counter() - tick
                isolated_rows += len(block)
                if isolated_rows % 64 == 0 or isolated_rows == len(index):
                    print(f"Cached isolated targets for {isolated_rows}/{len(index)} images", flush=True)
            cache["isolated"] = isolated[:isolated_rows]
    files = {}
    for name, array in cache.items():
        retained = array if name == "isolated" else array[:complete]
        if not np.isfinite(retained).all():
            raise ValueError(f"Non-finite cached {name} vectors")
        files[name] = save(output / f"{name}.npy", retained)
    region_index = [
        {"image_row": i, "coco_image_id": row["coco_image_id"], "split": row["split"],
         "quadrant": q, "region": region, "historical_caption_ordinal": 0, "historical_caption_array_row": 5 * i}
        for i, row in enumerate(index) for q, region in enumerate(REGIONS)
    ]
    write_json(output / "009a_index.json", region_index)
    write_json(output / "009a_cache_manifest.json", {
        "source_index_sha256": SOURCE_INDEX_SHA, "source_cache_manifest_sha256": SOURCE_MANIFEST_SHA,
        "source_dataset_manifest_sha256": DATASET_MANIFEST_SHA, "model_manifest_sha256": MODEL_MANIFEST_SHA,
        "dinov2": models["dinov2"], "minilm": models["minilm"],
        "caption_array_sha256": caption["sha256"], "caption_array_shape": caption["shape"],
        "historical_caption_encoding_seconds": caption["embedding_seconds"],
        "historical_caption_worker_wall_seconds": caption["worker_wall_seconds"],
        "historical_caption_worker_peak_rss_kib": caption["peak_rss_kib"],
        "index_sha256": digest(output / "009a_index.json"),
        "intervention_sha256": digest(output / "009a_intervention.json"),
        "arrays": files, "array_storage_bytes": sum(r["bytes"] for r in files.values()),
        "complete_core_images": complete, "complete_isolated_images": isolated_rows,
        "model_load_wall_seconds": model_seconds, "preprocessing_and_verification_seconds": preprocessing,
        "intervention_seconds": probe_seconds, "encoding_wall_seconds": perf_counter() - start,
        "forward_times_seconds": times, "image_forward_counts": views, "batch_forward_calls": batches,
        "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
        "verified_historical_coco_jpeg_bytes": verified_image_bytes, "new_download_payload_bytes": 0,
        "encoding_allocation_seconds": ENCODE_BUDGET, "total_resource_budget_seconds": BUDGET,
        "device": "cpu", "threads": 2, "offline": True,
        "versions": {name: version(name) for name in ("torch", "numpy", "Pillow", "transformers", "safetensors")},
    })
    print(f"Encoding complete: {complete} core images, {isolated_rows} isolated images, {perf_counter()-start:.2f}s.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("assets", "weights", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.assets, args.weights, args.output)
