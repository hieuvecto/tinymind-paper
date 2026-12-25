"""Encode the frozen COCO subset with the exact verified EXP006A encoder assets."""
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
prior = run_path(str(ROOT / "scripts/006a_encode.py"))
digest, read_json, write_json, verify_file = (prior[key] for key in ("digest", "read_json", "write_json", "verify_file"))
SPECS = prior["SPECS"]
MODEL_MANIFEST = ROOT / "manifests/006a_model_manifest.json"


def encode(args, name):
    import torch
    from torch.nn.functional import normalize
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, CLIPModel

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = perf_counter()
    model_name, batch_size, _, dimension = SPECS[name]
    is_text = name.endswith("_text")
    models = read_json(MODEL_MANIFEST)
    record = models[model_name]
    directory = args.minilm if model_name == "minilm" else args.flickr / "models" / model_name
    for item in record["files"]:
        if item["path"] != "pytorch_model.bin":
            verify_file(directory / item["path"], item)
    if model_name == "clip":
        verify_file(directory / "model.safetensors", record["conversion"]["target"])
    provenance = read_json(args.inputs / "008a_dataset.json")
    index_file = args.inputs / "008a_index.json"
    private_file = args.assets / "selected_private.json"
    if (digest(index_file) != provenance["index_sha256"]
            or digest(private_file) != provenance["private_selection_sha256"]):
        raise ValueError("Frozen COCO selection hash mismatch")
    selected = read_json(private_file)
    index = read_json(index_file)
    if len(selected) != 456 or len(index) != 456 or any(len(row["captions"]) != 5 for row in selected):
        raise ValueError("Unexpected frozen COCO selection shape")
    if is_text:
        items = [text for row in selected for text in row["captions"]]
    else:
        items = [args.assets / row["image_path"] for row in selected]
        if any(digest(path) != row["file_sha256"] for path, row in zip(items, index, strict=True)):
            raise ValueError("Frozen COCO image hash mismatch")
    tick = perf_counter()
    model_type = CLIPModel if model_name == "clip" else AutoModel
    model = model_type.from_pretrained(directory, use_safetensors=True, local_files_only=True)
    model = model.to("cpu").eval().requires_grad_(False)
    if is_text:
        processor = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        max_length = processor.model_max_length if model_name == "clip" else record["max_tokens"]
    else:
        processor = AutoImageProcessor.from_pretrained(directory, use_fast=False, local_files_only=True)
    load_time = perf_counter() - tick

    tick = perf_counter()
    values = np.empty((len(items), dimension), dtype=np.float32)
    with torch.inference_mode():
        for offset in range(0, len(items), batch_size):
            batch = items[offset:offset + batch_size]
            if is_text:
                tokens = processor(batch, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
                if model_name == "clip":
                    batch_values = model.get_text_features(**tokens)
                else:
                    hidden = model(**tokens).last_hidden_state
                    mask = tokens["attention_mask"].unsqueeze(-1)
                    batch_values = (hidden * mask).sum(1) / mask.sum(1)
            else:
                images = []
                for path in batch:
                    with Image.open(path) as image:
                        images.append(image.convert("RGB"))
                pixels = processor(images=images, return_tensors="pt")
                batch_values = (model.get_image_features(**pixels) if model_name == "clip"
                                else model(**pixels).last_hidden_state[:, 0])
            if model_name != "dinov2":
                batch_values = normalize(batch_values, dim=-1)
            values[offset:offset + len(batch)] = batch_values.numpy()
    encoding_time = perf_counter() - tick
    if not np.isfinite(values).all() or np.any(np.linalg.norm(values, axis=1) == 0):
        raise ValueError("Encoder output contains non-finite or zero vectors")
    path = args.output / f"{name}.npy"
    with path.open("xb") as stream:
        np.save(stream, values, allow_pickle=False)
    write_json(args.output / f"{name}.json", {
        "path": path.name, "shape": list(values.shape), "dtype": str(values.dtype),
        "sha256": digest(path), "bytes": path.stat().st_size, "encoder": model_name, "batch_size": batch_size,
        "index_sha256": digest(index_file), "model_load_seconds": load_time, "embedding_seconds": encoding_time,
        "worker_wall_seconds": perf_counter() - start, "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
    })
    print(f"{name}: encoded {len(items)} rows in {encoding_time:.2f}s", flush=True)


def run(args):
    args.output.mkdir(parents=True)
    tick = perf_counter()
    for name in SPECS:
        remaining = args.timeout - (perf_counter() - tick)
        subprocess.run([sys.executable, str(ROOT / "scripts/006a_offline.py"), __file__,
                        "--worker", name, "--flickr", str(args.flickr), "--assets", str(args.assets),
                        "--minilm", str(args.minilm), "--inputs", str(args.inputs), "--output", str(args.output)],
                       check=True, timeout=remaining)
    arrays = {name: read_json(args.output / f"{name}.json") for name in SPECS}
    write_json(args.output / "008a_cache_manifest.json", {
        "arrays": arrays, "index_sha256": digest(args.inputs / "008a_index.json"),
        "dataset_manifest_sha256": digest(args.inputs / "008a_dataset.json"),
        "historical_model_manifest_sha256": digest(MODEL_MANIFEST),
        "array_storage_bytes": sum(r["bytes"] for r in arrays.values()),
        "encoder_wall_seconds": perf_counter() - tick,
        "encoder_peak_rss_kib": max(r["peak_rss_kib"] for r in arrays.values()),
        "device": "cpu", "threads": 2, "network": "offline guard",
        "packages": {package: version(package) for package in ("torch", "transformers", "tokenizers", "safetensors", "Pillow")},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("flickr", "minilm", "assets", "inputs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--worker", choices=SPECS)
    parser.add_argument("--timeout", type=int, default=1100)
    options = parser.parse_args()
    if options.worker:
        encode(options, options.worker)
    else:
        run(options)
