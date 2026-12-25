"""Generate the four Flickr8k representation arrays from verified local assets."""
import argparse
from importlib.metadata import version
import platform
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
helpers = run_path(str(ROOT / "scripts/006a_prepare_inputs.py"))
digest = helpers["digest"]
read_json = helpers["read_json"]
write_json = helpers["write_json"]
SPECS = {
    "dinov2_image": ("dinov2", 16, 1100, 384),
    "minilm_text": ("minilm", 64, 5500, 384),
    "clip_image": ("clip", 24, 1100, 512),
    "clip_text": ("clip", 64, 5500, 512),
}


def verify_file(path, record):
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"Asset verification failed: {path}")


def encode(args, name):
    started = perf_counter()
    import torch
    from torch.nn import functional as functional
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, CLIPModel

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model_name, batch_size, rows, dim = SPECS[name]
    text = name.endswith("_text")
    model_dir = args.minilm if model_name == "minilm" else args.assets / "models" / model_name
    model_info = read_json(args.inputs / "006a_model_manifest.json")[model_name]
    for item in model_info["files"]:
        if item["path"] != "pytorch_model.bin":
            verify_file(model_dir / item["path"], item)
    if model_name == "clip":
        verify_file(model_dir / "model.safetensors", model_info["conversion"]["target"])

    index_path = args.inputs / "006a_index.json"
    selection = args.assets / "selected_private.json"
    provenance = read_json(args.inputs / "006a_dataset_manifest.json")
    if (digest(index_path) != provenance["image_and_caption_index_sha256"]
            or digest(selection) != provenance["private_selection_sha256"]):
        raise ValueError("Selected source rows differ from the verified manifest")
    index = read_json(index_path)
    selected = read_json(selection)
    if text:
        items = [caption for image in selected for caption in image["captions"]]
    else:
        items = [args.assets / "images" / item["path"] for item in selected]
        for item, row in zip(items, index, strict=True):
            if digest(item) != row["file_sha256"]:
                raise ValueError("Cached source image differs from the verified manifest")
    if len(items) != rows:
        raise ValueError("Unexpected embedding count")

    load_started = perf_counter()
    options = {"local_files_only": True, "use_safetensors": True}
    cls = CLIPModel if model_name == "clip" else AutoModel
    model = cls.from_pretrained(model_dir, **options).to("cpu").eval().requires_grad_(False)
    if text:
        processor = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        max_length = processor.model_max_length if model_name == "clip" else model_info["max_tokens"]
    else:
        processor = AutoImageProcessor.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    load_seconds = perf_counter() - load_started
    print(f"{name}: loaded frozen float32 CPU model in {load_seconds:.3f}s", flush=True)

    vectors = np.empty((rows, dim), dtype=np.float32)
    encode_started = perf_counter()
    with torch.inference_mode():
        for offset in range(0, rows, batch_size):
            batch = items[offset:offset + batch_size]
            if text:
                inputs = processor(batch, truncation=True, max_length=max_length,
                                   padding=True, return_tensors="pt")
                if model_name == "clip":
                    values = model.get_text_features(**inputs)
                else:
                    tokens = model(**inputs).last_hidden_state
                    mask = inputs["attention_mask"].unsqueeze(-1)
                    values = (tokens * mask).sum(1) / mask.sum(1)
            else:
                images = []
                for path in batch:
                    with Image.open(path) as image:
                        images.append(image.convert("RGB"))
                inputs = processor(images=images, return_tensors="pt")
                if model_name == "clip":
                    values = model.get_image_features(**inputs)
                else:
                    values = model(**inputs).last_hidden_state[:, 0]
            if model_name != "dinov2":
                values = functional.normalize(values, dim=-1)
            vectors[offset:offset + len(batch)] = values.numpy()
            if offset == 0 or offset + len(batch) == rows or (offset // batch_size + 1) % 20 == 0:
                print(f"{name}: {offset + len(batch)}/{rows} in {perf_counter() - encode_started:.2f}s",
                      flush=True)

    encode_seconds = perf_counter() - encode_started
    if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Invalid embedding values")
    path = args.output / f"{name}.npy"
    with path.open("xb") as stream:
        np.save(stream, vectors, allow_pickle=False)
    write_json(args.output / f"{name}.json", {
        "path": path.name, "shape": list(vectors.shape), "dtype": str(vectors.dtype),
        "bytes": path.stat().st_size, "sha256": digest(path), "encoder": model_name,
        "index_sha256": digest(index_path), "batch_size": batch_size,
        "load_seconds": load_seconds, "embedding_seconds": encode_seconds,
        "worker_seconds": perf_counter() - started, "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
    })


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    for name in SPECS:
        remaining = args.timeout - (perf_counter() - started)
        if remaining <= 0:
            raise TimeoutError("Encoding time budget exhausted")
        command = [sys.executable, str(ROOT / "scripts/006a_offline.py"), __file__, "--assets", str(args.assets), "--minilm", str(args.minilm),
                   "--inputs", str(args.inputs), "--output", str(args.output), "--worker", name]
        subprocess.run(command, check=True, timeout=remaining)
    records = {name: read_json(args.output / f"{name}.json") for name in SPECS}
    write_json(args.output / "006a_cache_manifest.json", {
        "arrays": records, "index_path": "006a_index.json",
        "index_sha256": digest(args.inputs / "006a_index.json"),
        "dataset_manifest_sha256": digest(args.inputs / "006a_dataset_manifest.json"),
        "model_manifest_sha256": digest(args.inputs / "006a_model_manifest.json"),
        "array_storage_bytes": sum(item["bytes"] for item in records.values()),
        "encoder_wall_seconds": perf_counter() - started,
        "encoder_peak_rss_kib": max(item["peak_rss_kib"] for item in records.values()),
        "device": "cpu", "threads_per_worker": 2, "network_policy": "offline socket guard",
        "python": platform.python_version(), "versions": {
            name: version(name) for name in ("numpy", "scipy", "Pillow", "torch", "transformers",
                                             "safetensors", "tokenizers", "huggingface-hub")
        },
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "minilm", "inputs", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--worker", choices=SPECS)
    parser.add_argument("--timeout", type=int, default=1100)
    arguments = parser.parse_args()
    if arguments.worker:
        encode(arguments, arguments.worker)
    else:
        run(arguments)
