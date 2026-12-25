"""Fetch pinned Flickr8k metadata and model files, without copying the full dataset."""
import argparse
from pathlib import Path
from runpy import run_path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
helpers = run_path(str(ROOT / "scripts/006a_prepare_inputs.py"))
FLICKR_REVISION = helpers["FLICKR_REVISION"]
read_json = helpers["read_json"]
repository_file = helpers["repository_file"]
HF = "https://huggingface.co"
GITHUB_LICENSE_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
SOURCE_BUDGET = 2_000_000_000


def fetch(url, path, accept=None, max_bytes=SOURCE_BUDGET):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    headers = {"Accept": accept} if accept else {}
    try:
        total = 0
        with urlopen(Request(url, headers=headers), timeout=60) as response, temporary.open("wb") as stream:
            while payload := response.read(1024 * 1024):
                total += len(payload)
                if total > max_bytes:
                    raise ValueError(f"Download exceeded declared size for {path.name}")
                stream.write(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def pinned(asset_type, repo, revision, metadata_path, files):
    fetch(f"{HF}/api/{asset_type}/{repo}/revision/{revision}?blobs=true", metadata_path, max_bytes=4_000_000)
    api = read_json(metadata_path)
    if api["id"] != repo or api["sha"] != revision:
        raise ValueError(f"Wrong repository or commit in metadata: {repo}")
    entries = {item["rfilename"]: item for item in api["siblings"]}
    prefix = "datasets/" if asset_type == "datasets" else ""
    for name, path in files.items():
        fetch(f"{HF}/{prefix}{repo}/resolve/{revision}/{name}", path, max_bytes=entries[name]["size"])
        repository_file(path, entries[name])


def prepare(assets, minilm):
    provenance = assets / "provenance"
    data = assets / "data"
    metadata_files = {f"{split}/metadata.csv": data / f"{split}_metadata.csv"
                      for split in ("train", "dev", "test")}
    metadata_files.update({name: data / name for name in ("README.md", "build_summary.json")})
    pinned("datasets", "intro/flickr8k", FLICKR_REVISION, provenance / "flickr8k.json", metadata_files)
    fetch("https://api.github.com/repos/jbrownlee/Datasets/releases/assets/11153236",
          provenance / "original_text.zip", "application/octet-stream", max_bytes=2_340_801)
    fetch("https://hockenmaier.cs.illinois.edu/Framing_Image_Description/KCCA.html",
          provenance / "flickr_original.html", max_bytes=100_000)
    fetch("https://hockenmaier.cs.illinois.edu/8k-pictures.html",
          provenance / "8k-pictures.html.source", max_bytes=5_000_000)
    verify = run_path(str(ROOT / "scripts/006a_verify_models.py"))
    for model, (repo, revision) in verify["MODELS"].items():
        pinned("models", repo, revision, provenance / (repo.split("/")[1] + ".json"),
               {name: assets / "models" / model / name for name in verify["FILES"][model]})
    repo = "sentence-transformers/all-MiniLM-L6-v2"
    exp002 = read_json(ROOT / "results/002_cache_manifest.json")["models"]["all-MiniLM-L6-v2"]
    files = {item["path"].split("/", 2)[2]: minilm / item["path"].split("/", 2)[2]
             for item in exp002["model_files"]}
    pinned("models", repo, verify["MINILM_REVISION"], provenance / "minilm_api.json",
           files | {"README.md": provenance / "minilm_card.md"})
    fetch(f"https://api.github.com/repos/openai/CLIP/commits/{GITHUB_LICENSE_REVISION}",
          provenance / "clip_github_head.json", max_bytes=100_000)
    fetch(f"https://raw.githubusercontent.com/openai/CLIP/{GITHUB_LICENSE_REVISION}/LICENSE",
          provenance / "clip_license.txt", max_bytes=10_000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--minilm", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.assets, args.minilm)
