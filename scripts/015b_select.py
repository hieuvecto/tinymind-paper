"""Freeze an official, historical-disjoint COCO val2017 holdout."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIOR = run_path(str(ROOT / "scripts/008a_prepare_coco.py"))
read, write, digest, caption_key = (PRIOR[k] for k in ("read_json", "write_json", "digest", "caption_key"))
SEED = 151501
CAP = 2_000_000_000
TARGET = 1000
MINIMUM = 500
BUDGET = 1800
BASE = "revision-withheld"


def historical(flickr, official):
    source = PRIOR["source_flickr"](flickr)
    excluded = dict(images=set(), photos=set(source["photo_ids"]), rgb=set(source["pixel_hashes"]),
                    captions=set(), keys=set(source["caption_keys"]))
    inputs = {"Flickr8k_index_sha256": source["index_sha256"],
              "Flickr8k_private_selection_sha256": source["selection_sha256"]}
    sets = {}
    for domain, name in (("008a", "008a_dataset.json"), ("011a", "011a_dataset.json")):
        manifest = read(ROOT / "manifests" / name)
        index_path = ROOT / f"cache/{domain}/{domain}_index.json"
        if digest(index_path) != manifest["index_sha256"]:
            raise ValueError(f"Unverified historical index {domain}")
        index = read(index_path)
        if len(index) != 456:
            raise ValueError(f"Unexpected historical index length {domain}")
        ids = set()
        groups = {}
        for row in index:
            ident = row["coco_image_id"]
            photos, caps, licenses, _ = official[row["split"]]
            photo = photos[ident]
            url, flickr_id = PRIOR["official_image"](photo, row["split"])
            all_captions = sorted(caps[ident])
            keys = [caption_key(t) for _, t in all_captions[:5]]
            classes = [groups.setdefault(k, len(groups)) for k in keys]
            if (row["caption_ids"] != [i for i, _ in all_captions[:5]]
                    or row["caption_classes"] != classes or row["flickr_photo_id"] != flickr_id
                    or row["coco_url"] != url or row["license_id"] != photo["license"]
                    or row["license_id"] not in licenses or ident in excluded["images"]):
                raise ValueError(f"Official identity mismatch for {domain} image {ident}")
            ids.add(ident)
            excluded["images"].add(ident)
            excluded["photos"].add(flickr_id)
            excluded["rgb"].add(row["decoded_rgb_sha256"])
            excluded["captions"].update(i for i, _ in all_captions)
            excluded["keys"].update(caption_key(t) for _, t in all_captions)
        sets[domain] = ids
        inputs[f"{domain}_index_sha256"] = digest(index_path)
    quadrants = ROOT / "cache/009a/009a_index.json"
    expected = next(line.split()[0] for line in (ROOT / "manifests/009a_SHA256SUMS").read_text().splitlines()
                    if line.endswith("  cache/009a/009a_index.json"))
    if digest(quadrants) != expected:
        raise ValueError("Unverified EXP009A region index")
    region_rows = read(quadrants)
    if Counter(row["coco_image_id"] for row in region_rows) != Counter({i: 4 for i in sets["008a"]}):
        raise ValueError("EXP009A COCO membership does not match EXP008A")
    inputs["009a_index_sha256"] = expected
    return excluded, inputs


def overlap(ident, photo, caps, keys, historic, selected):
    if ident in historic["images"] or photo in historic["photos"]:
        return "historical_image_or_photo_id"
    if any(i in historic["captions"] for i, _ in caps) or keys & historic["keys"]:
        return "historical_caption_id_or_normalized_key"
    if ident in selected["images"] or photo in selected["photos"]:
        return "duplicate_accepted_image_or_photo_id"
    if keys & selected["keys"]:
        return "duplicate_accepted_normalized_caption"
    return None


def fetch(task, assets):
    order, row, url, _, _, _ = task
    try:
        return PRIOR["fetch_image"]((url, "val", row), assets), None
    except (OSError, ValueError) as error:
        # No raw paths, caption text or server response bodies enter the rejection ledger.
        return None, type(error).__name__


def select(args):
    start = perf_counter()
    output, assets = args.output, args.assets
    output.mkdir()
    assets.mkdir()
    metadata, members = PRIOR["archive_metadata"](args.archive)
    old = read(ROOT / "manifests/008a_dataset.json")
    if members != old["verified_caption_members"]:
        raise ValueError("Official COCO annotation member hashes changed")
    official = {split: PRIOR["parse_split"](metadata[split], split) for split in ("train", "val")}
    del metadata
    excluded, historical_inputs = historical(args.flickr, official)
    photos, by_image, licenses, _ = official["val"]
    pool = np.random.default_rng(SEED).permutation(sorted(photos)).tolist()
    selected = {k: set() for k in ("images", "photos", "rgb", "keys")}
    accepted, reasons = [], Counter()
    fetched = inspected = streak = 0
    stopped = None
    order = iter(enumerate(pool))
    rejects = output / "015b_rejections.jsonl"
    with rejects.open("x") as stream, ThreadPoolExecutor(max_workers=12) as workers:
        def reject(position, ident, reason, kind=None):
            reasons[reason] += 1
            stream.write(json.dumps(dict(position=position, coco_image_id=ident, reason=reason,
                                         error_kind=kind), sort_keys=True) + "\n")
            stream.flush()

        while len(accepted) < TARGET:
            if perf_counter() - start >= BUDGET:
                stopped = "Selection wall budget exhausted"
                break
            batch = []
            while len(batch) < min(24, TARGET - len(accepted)):
                item = next(order, None)
                if item is None:
                    break
                position, ident = item
                row = photos[ident]
                caps = sorted((i, t) for i, t in by_image[ident] if caption_key(t))
                if len(caps) < 5:
                    reject(position, ident, "fewer_than_five_eligible_captions")
                    continue
                if not licenses.get(row["license"], {}).get("url"):
                    reject(position, ident, "unverified_license")
                    continue
                try:
                    url, fid = PRIOR["official_image"](row, "val")
                except ValueError:
                    reject(position, ident, "unverified_official_or_flickr_id")
                    continue
                keys = {caption_key(t) for _, t in caps}
                reason = overlap(ident, fid, caps, keys, excluded, selected)
                if reason:
                    reject(position, ident, reason)
                else:
                    batch.append((position, row, url, fid, caps, keys))
            if not batch:
                stopped = "Official validation pool exhausted"
                break
            views = workers.map(lambda task: fetch(task, assets), batch)
            for item, (image, failure) in zip(batch, views, strict=True):
                position, row, url, fid, caps, keys = item
                ident = row["id"]
                if image is None:
                    reject(position, ident, "official_fetch_or_JPEG_validation_failed", failure)
                    streak += 1
                    if streak >= 24:
                        stopped = "24 consecutive otherwise eligible official fetch or provenance failures"
                        break
                    continue
                streak = 0
                file, sha, rgb, received = image
                fetched += received
                inspected += file.stat().st_size
                if inspected > CAP:
                    reject(position, ident, "payload_budget_exceeded")
                    stopped = "2 GB inspected payload cap"
                    break
                reason = overlap(ident, fid, caps, keys, excluded, selected)
                if rgb in excluded["rgb"]:
                    reason = "historical_decoded_rgb"
                if rgb in selected["rgb"]:
                    reason = "duplicate_accepted_decoded_rgb"
                if reason:
                    reject(position, ident, reason)
                    continue
                selected["images"].add(ident)
                selected["photos"].add(fid)
                selected["rgb"].add(rgb)
                selected["keys"].update(keys)
                public = dict(split="val", selection_position=position, coco_image_id=ident, flickr_photo_id=fid,
                              coco_url=url, license_id=row["license"], file_sha256=sha, decoded_rgb_sha256=rgb,
                              caption_ids=[i for i, _ in caps[:5]])
                private = dict(image_path=str(file.relative_to(assets)), captions=[t for _, t in caps[:5]])
                accepted.append((public, private))
            print(f"accepted={len(accepted)} rejects={sum(reasons.values())} bytes={inspected}", flush=True)
            if stopped:
                break

    ordered = sorted(accepted, key=lambda item: item[0]["coco_image_id"])
    ledger, private = [], []
    classes = {}
    for row, mapping in ordered:
        row["caption_classes"] = [classes.setdefault(caption_key(t), len(classes)) for t in mapping["captions"]]
        ledger.append(row)
        private.append(mapping)
    assert all(not selected[k] & excluded[k] for k in selected)
    write(output / "015b_index.json", ledger)
    write(assets / "selected_private.json", private)
    write(output / "015b_selection_manifest.json", {
        "seed": SEED, "base": BASE, "scope": "official COCO val2017", "target": TARGET, "accepted": len(ledger),
        "minimum": MINIMUM, "status": "FROZEN" if len(ledger) >= MINIMUM else "INVALID",
        "stop_or_reduced_quota_reason": stopped, "archive_sha256": old["archive_sha256"],
        "caption_members": members, "annotation_license": old["annotation_license"], "terms_url": old["terms_url"],
        "historical_input_hashes": historical_inputs, "historical_counts": {k: len(v) for k, v in excluded.items()},
        "exclusions": dict(reasons), "photo_license_counts": dict(Counter(r["license_id"] for r in ledger)),
        "index_sha256": digest(output / "015b_index.json"), "rejections_sha256": digest(rejects),
        "private_selection_sha256": digest(assets / "selected_private.json"), "payload_bytes": fetched,
        "inspected_JPEG_bytes": inspected, "selected_JPEG_bytes": sum((assets / r["image_path"]).stat().st_size for r in private),
        "wall_seconds": perf_counter() - start, "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
    })
    if len(ledger) < MINIMUM:
        raise ValueError(stopped or "Fewer than 500 valid images")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("assets", "flickr", "archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    select(parser.parse_args())
