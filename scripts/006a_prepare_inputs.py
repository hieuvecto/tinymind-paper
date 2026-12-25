"""Verify Flickr8k against the original split archive and sample only needed images."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest, sha1, sha256
import json
from pathlib import Path
import struct
import time
import unicodedata
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FLICKR_REVISION = "c7a02cb487da0eca729e133194b0f842cb578c08"
ORIGINAL_ARCHIVE_SHA256 = "4992ddc8110e9aa49da5bf698522b0c8f11c448814a488584ee6bf040e5137e7"
COUNTS = {"train": 800, "dev": 100, "test": 200}
OFFICIAL_COUNTS = {"train": 6000, "dev": 1000, "test": 1000}


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def git_blob(path):
    payload = path.read_bytes()
    return sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def caption_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def rgb_hash(path):
    with Image.open(path) as src:
        image = src.convert("RGB")
    return sha256(struct.pack("<II", *image.size) + image.tobytes()).hexdigest()


def repository_file(path, record):
    if path.stat().st_size != record["size"]:
        raise ValueError(f"Incorrect file size: {path}")
    lfs = record.get("lfs")
    actual = digest(path) if lfs else git_blob(path)
    expected = lfs["sha256"] if lfs else record["blobId"]
    if actual != expected:
        raise ValueError(f"Incorrect pinned file hash: {path}")


def checked_metadata(assets):
    api_path = assets / "provenance/flickr8k.json"
    api = read_json(api_path)
    if api["id"] != "intro/flickr8k" or api["sha"] != FLICKR_REVISION:
        raise ValueError("Wrong pinned Flickr8k revision")
    files = {item["rfilename"]: item for item in api["siblings"]}
    archive_path = assets / "provenance/original_text.zip"
    if digest(archive_path) != ORIGINAL_ARCHIVE_SHA256:
        raise ValueError("Wrong original Flickr8k split archive")
    all_ids, splits, verified_sources = set(), {}, {}
    with ZipFile(archive_path) as original:
        official_captions = {}
        for line in original.read("Flickr8k.token.txt").decode().splitlines():
            parts = line.split("\t", maxsplit=1)
            if len(parts) == 2:
                key, text = parts
                if key in official_captions:
                    raise ValueError("Duplicated original caption identifier")
                official_captions[key] = text.strip()
        for split, expected in OFFICIAL_COUNTS.items():
            key = f"{split}/metadata.csv"
            metadata = assets / "data" / f"{split}_metadata.csv"
            repository_file(metadata, files[key])
            verified_sources[key] = {"bytes": metadata.stat().st_size, "sha256": digest(metadata)}
            ids_name = f"Flickr_8k.{split}Images.txt"
            ids = original.read(ids_name)
            official = set(ids.decode().split())
            with metadata.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            if (len(rows) != expected or len(official) != expected
                    or {r["file_name"] for r in rows} != official or official & all_ids):
                raise ValueError(f"Dataset ID or split error: {split}")
            all_ids.update(official)
            for row in rows:
                filename = row["file_name"]
                if Path(filename).name != filename or row["split"] != split:
                    raise ValueError("Unexpected image path")
                for caption in range(5):
                    if row[f"caption_{caption}"].strip() != official_captions[f"{filename}#{caption}"]:
                        raise ValueError(f"Caption ordering or source error: {split}")
                if f"{split}/{filename}" not in files:
                    raise ValueError("Pinned image file missing from split")
            splits[split] = sorted(rows, key=lambda row: row["file_name"])
            verified_sources[ids_name] = {"bytes": len(ids), "sha256": sha256(ids).hexdigest()}
    for filename in ("README.md", "build_summary.json"):
        path = assets / "data" / filename
        repository_file(path, files[filename])
        verified_sources[filename] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    return splits, files, verified_sources


def download(task, assets, files):
    split, row = task
    key = f"{split}/{row['file_name']}"
    file = assets / "images" / key
    record = files[key]
    received = 0
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        partial = file.with_suffix(".jpg.part")
        url = f"https://huggingface.co/datasets/intro/flickr8k/resolve/{FLICKR_REVISION}/{key}"
        for attempt in range(3):
            try:
                with urlopen(url, timeout=25) as s:
                    payload = s.read(record["size"] + 1)
                if len(payload) != record["size"]:
                    raise ValueError(f"Wrong HTTP payload size: {key}")
                received += len(payload)
                partial.write_bytes(payload)
                repository_file(partial, record)
                partial.replace(file)
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))
    repository_file(file, record)
    return key, rgb_hash(file), received


def select(assets, output):
    start = time.perf_counter()
    splits, files, verified_sources = checked_metadata(assets)
    rng = np.random.default_rng(60601)
    previous_captions, pixels, groups = set(), set(), {}
    indexed, private = [], []
    exclusion, totals = {}, Counter()
    with ThreadPoolExecutor(max_workers=8) as executor:
        for split, wanted in COUNTS.items():
            order = iter(rng.permutation(len(splits[split])))
            selected, rejected = [], Counter()
            previous_pixels = pixels.copy()
            captions_in_split = Counter()
            while len(selected) < wanted:
                candidates = []
                while len(candidates) < wanted - len(selected):
                    i = next(order, None)
                    if i is None:
                        raise ValueError(f"Insufficient verified images for fixed {split} sample")
                    row = splits[split][i]
                    captions = [row[f"caption_{j}"].strip() for j in range(5)]
                    normalized = [caption_key(text) for text in captions]
                    if not all(normalized):
                        rejected["missing_caption"] += 1
                    elif any(text in previous_captions for text in normalized):
                        rejected["cross_split_caption"] += 1
                    else:
                        candidates.append((row, captions, normalized))
                tasks = [(split, row) for row, _, _ in candidates]
                found = executor.map(lambda task: download(task, assets, files), tasks)
                for (key, pixels_sha, received), (_, captions, normalized) in zip(found, candidates, strict=True):
                    totals["bytes_downloaded_this_run"] += received
                    totals["candidate_image_payload_bytes"] += files[key]["size"]
                    if pixels_sha in pixels:
                        reason = "cross_split_pixels" if pixels_sha in previous_pixels else "within_split_pixels"
                        rejected[reason] += 1
                        continue
                    pixels.add(pixels_sha)
                    captions_in_split.update(normalized)
                    selected.append((key, pixels_sha, captions, normalized))
            previous_captions.update(captions_in_split)
            for key, pixels_sha, captions, normalized in sorted(selected):
                indexed.append({
                    "split": split, "source_id_sha256": sha256(Path(key).name.encode()).hexdigest(),
                    "file_sha256": files[key]["lfs"]["sha256"], "decoded_rgb_sha256": pixels_sha,
                    "caption_classes": [groups.setdefault(c, len(groups)) for c in normalized],
                })
                private.append({"path": key, "captions": captions})
            exclusion[split] = {
                "selected": len(selected), "excluded_candidates": dict(rejected),
                "within_split_normalized_collision_keys": sum(n > 1 for n in captions_in_split.values()),
                "within_split_normalized_collision_excess": sum(max(0, n-1) for n in captions_in_split.values()),
            }
            print(f"{split}: {exclusion[split]}", flush=True)
    output.mkdir(parents=True)
    write_json(output / "006a_index.json", indexed)
    write_json(assets / "selected_private.json", private)
    write_json(output / "006a_dataset_manifest.json", {
        "dataset": "intro/flickr8k", "revision": FLICKR_REVISION, "official_counts": OFFICIAL_COUNTS,
        "official_split_and_all_ordered_captions_verified": True,
        "original_split_archive_sha256": ORIGINAL_ARCHIVE_SHA256,
        "original_split_archive_release_asset_id": 11153236,
        "published_repository_metadata_sha256": digest(assets / "provenance/flickr8k.json"),
        "source_file_verification": verified_sources,
        "terms": {
            "noncommercial_research_page": "https://hockenmaier.cs.illinois.edu/Framing_Image_Description/KCCA.html",
            "caption_license_page": "https://hockenmaier.cs.illinois.edu/8k-pictures.html",
            "caption_license": "Original caption page says Attribution-ShareAlike but links to CC BY 3.0; no redistribution",
            "repack_license_label": "CC0-1.0; does not establish rights in individual photographs",
        },
        "selection_seed": 60601, "split_checks": exclusion,
        "image_and_caption_index_sha256": digest(output / "006a_index.json"),
        "private_selection_sha256": digest(assets / "selected_private.json"),
        "pixel_hash_order": "uint32-little-endian width, height, then decoded RGB bytes",
        "image_payload": dict(totals), "preparation_seconds": time.perf_counter() - start,
    })
    print(f"Selected {len(indexed)} images; image payload {dict(totals)}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    select(args.assets, args.output_dir)
