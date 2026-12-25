"""Verify pinned encoder assets and convert the official CLIP checkpoint on CPU."""
import argparse
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
helpers = run_path(str(ROOT / "scripts/006a_prepare_inputs.py"))
digest = helpers["digest"]
read_json = helpers["read_json"]
repository_file = helpers["repository_file"]
write_json = helpers["write_json"]
MODELS = {
    "dinov2": ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056"),
    "clip": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"),
}
FILES = {
    "dinov2": ("README.md", "config.json", "preprocessor_config.json", "model.safetensors"),
    "clip": ("README.md", "config.json", "preprocessor_config.json", "vocab.json", "merges.txt",
             "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "pytorch_model.bin"),
}
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CLIP_LICENSE_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"


def file_record(path, name=None):
    return {"path": name or path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def verify(assets, minilm, output):
    torch.set_num_threads(2)
    historical = read_json(ROOT / "results/002_cache_manifest.json")["models"]["all-MiniLM-L6-v2"]
    if historical["revision"] != MINILM_REVISION or historical["license"] != "apache-2.0":
        raise ValueError("Historical MiniLM revision or license differs")
    models = {}
    for key, (repo, revision) in MODELS.items():
        metadata_path = assets / "provenance" / (repo.split("/")[1] + ".json")
        metadata = read_json(metadata_path)
        if (metadata["id"], metadata["sha"]) != (repo, revision):
            raise ValueError(f"Unexpected revision for {repo}")
        files = {entry["rfilename"]: entry for entry in metadata["siblings"]}
        chosen = []
        for name in FILES[key]:
            path = assets / "models" / key / name
            repository_file(path, files[name])
            chosen.append(file_record(path, name) | {"published_file": files[name]})
        models[key] = {"repository": repo, "revision": revision, "files": chosen,
                       "published_metadata": file_record(metadata_path)}
    if read_json(assets / "provenance/dinov2-small.json")["cardData"]["license"] != "apache-2.0":
        raise ValueError("Unexpected DINOv2 license")
    models["dinov2"].update(license="apache-2.0", dimension=384, pooling="last_hidden_state CLS")
    minilm_files = []
    for entry in historical["model_files"]:
        name = entry["path"].split("/", 2)[2]
        if file_record(minilm / name, name) != (entry | {"path": name}):
            raise ValueError(f"Unexpected MiniLM asset: {name}")
        minilm_files.append(file_record(minilm / name, name))
    models["minilm"] = {
        "repository": historical["repository"], "revision": MINILM_REVISION,
        "license": historical["license"], "files": minilm_files, "dimension": 384,
        "max_tokens": historical["max_tokens"], "pooling": "masked mean and L2 norm",
        "historical_manifest_sha256": digest(ROOT / "results/002_cache_manifest.json"),
    }
    license_path = assets / "provenance/clip_license.txt"
    if (read_json(assets / "provenance/clip_github_head.json")["sha"] != CLIP_LICENSE_REVISION
            or "MIT License" not in license_path.read_text()):
        raise ValueError("OpenAI CLIP license verification failed")
    started = perf_counter()
    clip = assets / "models/clip"
    source = torch.load(clip / "pytorch_model.bin", map_location="cpu", weights_only=True)
    target_path = clip / "model.safetensors"
    if not target_path.exists():
        temporary = clip / "model.safetensors.part"
        save_file({key: value.detach().contiguous() for key, value in source.items()},
                  temporary, metadata={"format": "pt"})
        temporary.rename(target_path)
    target = load_file(target_path, device="cpu")
    if source.keys() != target.keys() or any(
        original.dtype != target[key].dtype or original.shape != target[key].shape
        or not torch.equal(original, target[key]) for key, original in source.items()
    ):
        raise ValueError("Converted CLIP tensors differ from official checkpoint")
    models["clip"].update(
        license="MIT in upstream OpenAI CLIP distribution; pinned Hugging Face card describes research use",
        license_url=f"https://github.com/openai/CLIP/blob/{CLIP_LICENSE_REVISION}/LICENSE",
        license_file=file_record(license_path), dimension=512, pooling="native projected and L2-normalized",
        conversion={"source": "pytorch_model.bin", "target": file_record(target_path),
                    "exact_tensor_count": len(source), "wall_seconds": perf_counter() - started,
                    "process_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss},
    )
    verify_dims = {
        "dinov2": read_json(assets / "models/dinov2/config.json")["hidden_size"],
        "minilm": read_json(minilm / "config.json")["hidden_size"],
        "clip": read_json(clip / "config.json")["projection_dim"],
    }
    if any(models[name]["dimension"] != size for name, size in verify_dims.items()):
        raise ValueError("Unexpected encoder hidden or projection dimension")
    write_json(output, models)
    print("Verified official DINOv2, CLIP, and historical MiniLM files and licences.")
    print(f"Verified exact CLIP safetensors conversion of {len(source)} tensors.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--minilm", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    verify(args.assets, args.minilm, args.output)
