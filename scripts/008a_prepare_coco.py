"""Verify official COCO annotations and select a Flickr8k-disjoint image benchmark."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from time import perf_counter, sleep
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
prior = run_path(str(ROOT / "scripts/006a_prepare_inputs.py"))
digest, caption_key, rgb_hash = (prior[name] for name in ("digest", "caption_key", "rgb_hash"))
read_json, write_json = prior["read_json"], prior["write_json"]
ARCHIVE = "annotations_trainval2017.zip"
ARCHIVE_URL = f"https://images.cocodataset.org/annotations/{ARCHIVE}"
ARCHIVE_SHA = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
ARCHIVE_BYTES = 252907541
SPLITS = {"train": 256, "val": 200}
COUNTS = {"train": (118287, 591753), "val": (5000, 25014)}


def numeric_photo_id(name):
    match = re.fullmatch(r"(\d+)_[^/]+\.(?:jpg|jpeg)", name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def source_flickr(source):
    selection_file = source / "selected_private.json"
    cached = ROOT / "cache/006a/006a_index.json"
    manifest = read_json(ROOT / "manifests/006a_dataset_manifest.json")
    expected = manifest["private_selection_sha256"]
    if digest(selection_file) != expected or digest(cached) != manifest["image_and_caption_index_sha256"]:
        raise ValueError("The Flickr8k selection does not match the historical manifest")
    selection, index = read_json(selection_file), read_json(cached)
    ids, filenames, pixels, captions, groups = set(), set(), set(), set(), {}
    for row, public in zip(selection, index, strict=True):
        path = Path(row["path"])
        if (path.parent.name != public["split"]
                or sha256(path.name.encode()).hexdigest() != public["source_id_sha256"]):
            raise ValueError("Flickr8k original file or split mismatch")
        photo = numeric_photo_id(path.name)
        if photo is None:
            raise ValueError("Unable to reconstruct an original Flickr photo ID")
        ids.add(photo)
        filenames.add(path.name)
        pixels.add(public["decoded_rgb_sha256"])
        keys = [caption_key(text) for text in row["captions"]]
        if len(keys) != 5 or not all(keys):
            raise ValueError("Unexpected historical caption count")
        if [groups.setdefault(key, len(groups)) for key in keys] != public["caption_classes"]:
            raise ValueError("Unexpected historical caption equivalence")
        captions.update(keys)
    if len(selection) != 1100 or len(pixels) != 1100:
        raise ValueError("Unexpected Flickr8k selection size")
    return {"photo_ids": ids, "filenames": filenames, "pixel_hashes": pixels, "caption_keys": captions,
            "selection_sha256": expected, "index_sha256": digest(cached)}


def archive_metadata(archive):
    if archive.stat().st_size != ARCHIVE_BYTES or digest(archive) != ARCHIVE_SHA:
        raise ValueError("Wrong COCO official archive size or SHA-256")
    data, files = {}, {}
    with ZipFile(archive) as package:
        for split in SPLITS:
            name = f"annotations/captions_{split}2017.json"
            record = package.getinfo(name)
            payload = package.read(name)  # ZipFile verifies member CRC on complete read.
            data[split] = json.loads(payload)
            files[name] = {"sha256": sha256(payload).hexdigest(), "bytes": len(payload), "crc32": f"{record.CRC:08x}"}
    return data, files


def parse_split(data, split):
    photos = {int(row["id"]): row for row in data["images"]}
    licenses = {int(row["id"]): row for row in data["licenses"]}
    count, annotations = COUNTS[split]
    if len(photos) != len(data["images"]) or len(photos) != count or len(data["annotations"]) != annotations:
        raise ValueError(f"Unexpected COCO {split} official counts")
    by_image = defaultdict(list)
    caption_ids = set()
    for item in data["annotations"]:
        image, ident = int(item["image_id"]), int(item["id"])
        if image not in photos or ident in caption_ids:
            raise ValueError(f"Invalid official annotation ownership in {split}")
        caption_ids.add(ident)
        text = item["caption"].strip()
        if text:
            by_image[image].append((ident, text))
    return photos, by_image, licenses, caption_ids


def official_image(row, split):
    ident = int(row["id"])
    name = f"{ident:012d}.jpg"
    official = urlparse(row["coco_url"])
    expected = f"/{split}2017/{name}"
    if official.hostname != "images.cocodataset.org" or official.path != expected or row["file_name"] != name:
        raise ValueError("Unexpected official image URL or filename")
    raw_flickr = urlparse(row["flickr_url"])
    flickr_id = numeric_photo_id(Path(raw_flickr.path).name)
    is_flickr = raw_flickr.hostname and (
        raw_flickr.hostname.endswith(".staticflickr.com") or raw_flickr.hostname.endswith(".static.flickr.com")
    )
    if not is_flickr or flickr_id is None:
        raise ValueError("Missing original Flickr image identity")
    return f"https://images.cocodataset.org{expected}", flickr_id


def fetch_image(task, assets):
    url, split, row = task
    path = assets / "images" / split / row["file_name"]
    path.parent.mkdir(parents=True, exist_ok=True)
    received = 0
    if not path.exists():
        for attempt in range(3):
            try:
                with urlopen(url, timeout=18) as response:
                    payload = response.read(5_000_001)
                if not payload or len(payload) > 5_000_000:
                    raise ValueError("Invalid candidate image byte count")
                received += len(payload)
                part = path.with_suffix(".part")
                part.write_bytes(payload)
                with Image.open(part) as image:
                    image.verify()
                part.replace(path)
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                sleep(1.5 * (attempt + 1))
    with Image.open(path) as image:
        if image.format != "JPEG" or image.size != (row["width"], row["height"]):
            raise ValueError(f"Downloaded photo disagrees with official metadata: {row['id']}")
    return path, digest(path), rgb_hash(path), received


def select(assets, source, output):
    start = perf_counter()
    flickr = source_flickr(source)
    archive = assets / ARCHIVE
    from_archive, members = archive_metadata(archive)
    releases = {split: parse_split(from_archive[split], split) for split in SPLITS}
    del from_archive
    train_ids, val_ids = (set(releases[s][0]) for s in SPLITS)
    train_caps, val_caps = (releases[s][3] for s in SPLITS)
    if train_ids & val_ids or train_caps & val_caps:
        raise ValueError("Official COCO split image or caption IDs overlap")
    rng = np.random.default_rng(80801)
    selected_ids, selected_flickr, chosen_pixels = set(), set(), set()
    train_captions, equivalences, exclusions = set(), {}, {}
    records, private = [], []
    download_bytes = successful_candidate_bytes = 0
    license_catalog = {}
    with ThreadPoolExecutor(max_workers=5) as executor:
        for split, count in SPLITS.items():
            photos, annotations, licenses, _ = releases[split]
            for key, item in licenses.items():
                if key in license_catalog and license_catalog[key] != item:
                    raise ValueError("Different COCO license catalogs across splits")
                license_catalog[key] = item
            order = iter(rng.permutation(sorted(photos)).tolist())
            accepted, rejected, local_caps = [], Counter(), set()
            while len(accepted) < count:
                pending = []
                while len(pending) < min(10, count - len(accepted)):
                    ident = next(order, None)
                    if ident is None:
                        raise ValueError(f"Could not fill independent COCO {split} quota")
                    row = photos[ident]
                    captions = sorted(annotations[ident])
                    if len(captions) < 5:
                        rejected["fewer_than_five_captions"] += 1
                        continue
                    license_id = int(row["license"])
                    if not licenses.get(license_id, {}).get("url"):
                        rejected["missing_image_license"] += 1
                        continue
                    try:
                        url, photo_id = official_image(row, split)
                    except ValueError:
                        rejected["unverifiable_image_id"] += 1
                        continue
                    all_keys = {caption_key(text) for _, text in captions}
                    if photo_id in flickr["photo_ids"] or row["file_name"] in flickr["filenames"]:
                        rejected["flickr8k_photo_id"] += 1
                    elif photo_id in selected_flickr or ident in selected_ids:
                        rejected["coco_duplicate_photo_id"] += 1
                    elif all_keys & flickr["caption_keys"]:
                        rejected["flickr8k_caption"] += 1
                    elif all_keys & train_captions:
                        rejected["coco_cross_split_caption"] += 1
                    else:
                        pending.append((url, row, photo_id, license_id, captions[:5], all_keys))
                images = executor.map(lambda x: fetch_image((x[0], split, x[1]), assets), pending)
                for candidate, item in zip(pending, images, strict=True):
                    url, row, photo_id, license_id, captions, keys = candidate
                    path, file_sha, pixel_sha, received = item
                    download_bytes += received
                    successful_candidate_bytes += path.stat().st_size
                    if photo_id in selected_flickr:
                        rejected["coco_duplicate_photo_id"] += 1
                    elif pixel_sha in flickr["pixel_hashes"]:
                        rejected["flickr8k_rgb"] += 1
                    elif pixel_sha in chosen_pixels:
                        rejected["coco_duplicate_rgb"] += 1
                    else:
                        chosen_pixels.add(pixel_sha)
                        selected_flickr.add(photo_id)
                        selected_ids.add(row["id"])
                        local_caps.update(keys)
                        accepted.append((row["id"], license_id, url, row["flickr_url"], file_sha,
                                         pixel_sha, photo_id, captions, path))
            if split == "train":
                train_captions = local_caps
            labels = Counter()
            license_counts = Counter()
            for ident, license_id, url, flickr_url, file_sha, pixel_sha, photo_id, captions, path in sorted(accepted):
                keys = [caption_key(text) for _, text in captions]
                labels.update(keys)
                license_counts[license_id] += 1
                records.append({"split": split, "coco_image_id": ident, "license_id": license_id,
                                "coco_url": url, "flickr_url": flickr_url, "flickr_photo_id": photo_id,
                                "file_sha256": file_sha, "decoded_rgb_sha256": pixel_sha,
                                "caption_ids": [ident for ident, _ in captions],
                                "caption_classes": [equivalences.setdefault(key, len(equivalences)) for key in keys]})
                private.append({"image_path": str(path.relative_to(assets)), "captions": [text for _, text in captions]})
            exclusions[split] = {
                "selected": len(accepted), "excluded_by_first_rule": dict(rejected),
                "selected_license_counts": dict(license_counts),
                "scored_caption_collision_keys": sum(value > 1 for value in labels.values()),
                "scored_caption_collision_excess": sum(value - 1 for value in labels.values() if value > 1),
            }
            print(f"{split}: {exclusions[split]}", flush=True)
    output.mkdir(parents=True)
    write_json(output / "008a_index.json", records)
    private_file = assets / "selected_private.json"
    write_json(private_file, private)
    prov = assets / "provenance"
    terms = prov / "terms.html"
    download_index = prov / "coco-download.html"
    checksum_index = prov / "tfds-coco-checksums.txt"
    write_json(output / "008a_dataset.json", {
        "official_archive_url": ARCHIVE_URL, "archive_bytes": ARCHIVE_BYTES, "archive_sha256": digest(archive),
        "verified_caption_members": members, "published_counts": COUNTS, "selection_seed": 80801,
        "archive_obtained_from": (prov / "archive_source_url.txt").read_text().strip(),
        "terms_url": "https://cocodataset.org/dataset/termsofuse.htm", "terms_sha256": digest(terms),
        "official_download_page_sha256": digest(download_index),
        "published_checksum_source": "https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/coco.txt",
        "published_checksum_source_sha256": digest(checksum_index),
        "annotation_license": "CC BY 4.0, COCO Consortium",
        "photo_license_policy": "Individual licenses in official COCO metadata. Raw photos stay local.",
        "photo_license_catalog": license_catalog, "selection_summary": exclusions,
        "index_sha256": digest(output / "008a_index.json"), "private_selection_sha256": digest(private_file),
        "flickr8k_selection_sha256": flickr["selection_sha256"], "flickr8k_index_sha256": flickr["index_sha256"],
        "flickr8k_reference_counts": {key: len(flickr[key]) for key in ("photo_ids", "filenames", "pixel_hashes", "caption_keys")},
        "new_image_download_payload_bytes": download_bytes, "selected_candidate_payload_bytes": successful_candidate_bytes,
        "source_preparation_wall_seconds": perf_counter() - start,
    })
    print(f"Verified {len(records)} independent COCO images, {download_bytes} image payload bytes.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--flickr", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    select(args.assets, args.flickr, args.output)
