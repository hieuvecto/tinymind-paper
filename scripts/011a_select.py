"""Select a new official COCO sample disjoint from historical experiment samples."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from runpy import run_path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
prior = run_path(str(ROOT / "scripts/008a_prepare_coco.py"))
digest, read, write, key = (prior[k] for k in ("digest", "read_json", "write_json", "caption_key"))


def historical_keys(flickr_assets, coco_assets, official):
    known = prior["source_flickr"](flickr_assets)
    manifest = read(ROOT / "manifests/008a_dataset.json")
    index = ROOT / "cache/008a/008a_index.json"
    private = coco_assets / "selected_private.json"
    if digest(index) != manifest["index_sha256"] or digest(private) != manifest["private_selection_sha256"]:
        raise ValueError("Historical COCO selection hash mismatch")
    ids = set()
    coco_keys = set()
    for row, raw in zip(read(index), read(private), strict=True):
        ident, split = row["coco_image_id"], row["split"]
        photos, captions, licenses, _ = official[split]
        photo = photos[ident]
        url, flickr_id = prior["official_image"](photo, split)
        original = sorted(captions[ident])
        if (ident in ids or row["flickr_photo_id"] != flickr_id or row["coco_url"] != url
                or row["caption_ids"] != [i for i, _ in original[:5]]
                or raw["captions"] != [t for _, t in original[:5]]
                or raw["image_path"] != f"images/{split}/{photo['file_name']}"
                or row["license_id"] != photo["license"] or photo["license"] not in licenses):
            raise ValueError("Historical COCO selection disagrees with official metadata")
        ids.add(ident)
        known["photo_ids"].add(flickr_id)
        known["filenames"].add(photo["file_name"])
        known["pixel_hashes"].add(row["decoded_rgb_sha256"])
        coco_keys.update(key(t) for _, t in original)
    if len(ids) != 456 or len(known["filenames"]) != 1556 or len(known["pixel_hashes"]) != 1556:
        raise ValueError("Incomplete or overlapping historical image identities")
    known["caption_keys"].update(coco_keys)
    return ids, known


def select(assets, flickr, previous, output):
    start = perf_counter()
    archive = previous / prior["ARCHIVE"]
    metadata, members = prior["archive_metadata"](archive)
    source_manifest = read(ROOT / "manifests/008a_dataset.json")
    if members != source_manifest["verified_caption_members"]:
        raise ValueError("Official annotation member hashes changed")
    for filename, field in (("terms.html", "terms_sha256"), ("coco-download.html", "official_download_page_sha256")):
        if digest(previous / "provenance" / filename) != source_manifest[field]:
            raise ValueError("Historical official source/license evidence changed")
    official = {split: prior["parse_split"](metadata[split], split) for split in ("train", "val")}
    del metadata
    if set(official["train"][0]) & set(official["val"][0]) or official["train"][3] & official["val"][3]:
        raise ValueError("Official train and val image or caption IDs overlap")
    historical_ids, historical = historical_keys(flickr, previous, official)
    rng = np.random.default_rng(111101)
    chosen_ids, chosen_flickr, chosen_pixels, train_labels = set(), set(), set(), set()
    index, private, summary, equivalences = [], [], {}, {}
    downloaded, inspected_bytes = 0, 0
    with ThreadPoolExecutor(max_workers=5) as workers:
        for split, n in (("train", 256), ("val", 200)):
            photos, captions, licenses, _ = official[split]
            order = iter(rng.permutation(sorted(photos)).tolist())
            selected, exclusions, split_labels = [], Counter(), set()
            while len(selected) < n:
                batch = []
                while len(batch) < min(10, n - len(selected)):
                    ident = next(order, None)
                    if ident is None:
                        raise ValueError(f"Unable to fill {split} quota")
                    row = photos[ident]
                    caps = sorted(captions[ident])
                    if len(caps) < 5:
                        exclusions["fewer_than_five_captions"] += 1
                        continue
                    if not licenses.get(int(row["license"]), {}).get("url"):
                        exclusions["missing_image_license"] += 1
                        continue
                    try:
                        url, flickr_id = prior["official_image"](row, split)
                    except ValueError:
                        exclusions["unverifiable_image_id"] += 1
                        continue
                    labels = {key(t) for _, t in caps}
                    if ident in historical_ids or flickr_id in historical["photo_ids"] or row["file_name"] in historical["filenames"]:
                        exclusions["historical_image_identity"] += 1
                    elif ident in chosen_ids or flickr_id in chosen_flickr:
                        exclusions["duplicate_new_identity"] += 1
                    elif labels & historical["caption_keys"]:
                        exclusions["historical_caption"] += 1
                    elif labels & train_labels:
                        exclusions["cross_split_caption"] += 1
                    else:
                        batch.append((url, row, flickr_id, caps[:5], labels))
                views = workers.map(lambda x: prior["fetch_image"]((x[0], split, x[1]), assets), batch)
                for item, (file, raw_sha, rgb_sha, received) in zip(batch, views, strict=True):
                    url, row, flickr_id, caps, labels = item
                    downloaded += received
                    inspected_bytes += file.stat().st_size
                    if inspected_bytes > 2_000_000_000:
                        raise ValueError("2 GB payload limit reached")
                    if rgb_sha in historical["pixel_hashes"]:
                        exclusions["historical_rgb"] += 1
                    elif rgb_sha in chosen_pixels or flickr_id in chosen_flickr:
                        exclusions["duplicate_new_rgb_or_identity"] += 1
                    else:
                        ident = row["id"]
                        chosen_ids.add(ident)
                        chosen_flickr.add(flickr_id)
                        chosen_pixels.add(rgb_sha)
                        split_labels.update(labels)
                        selected.append((ident, url, row, flickr_id, caps, raw_sha, rgb_sha, file))
            if split == "train":
                train_labels = split_labels
            license_counts, observed_labels = Counter(), Counter()
            for ident, url, row, fid, caps, raw_sha, rgb_sha, file in sorted(selected):
                texts = [t for _, t in caps]
                keys = [key(t) for t in texts]
                observed_labels.update(keys)
                license_counts[row["license"]] += 1
                index.append({"split": split, "coco_image_id": ident, "flickr_photo_id": fid, "coco_url": url,
                              "flickr_url": row["flickr_url"], "license_id": row["license"], "file_sha256": raw_sha,
                              "decoded_rgb_sha256": rgb_sha, "caption_ids": [i for i, _ in caps],
                              "caption_classes": [equivalences.setdefault(k, len(equivalences)) for k in keys]})
                private.append({"image_path": str(file.relative_to(assets)), "captions": texts})
            summary[split] = {"images": n, "excluded": dict(exclusions), "licenses": dict(license_counts),
                              "caption_collision_excess": sum(v - 1 for v in observed_labels.values())}
            print(split, summary[split], flush=True)
    output.mkdir(parents=True)
    write(output / "011a_index.json", index)
    write(assets / "selected_private.json", private)
    write(output / "011a_dataset.json", {
        "seed": 111101, "historical_coco_images": len(historical_ids), "historical_flickr8k_images": 1100,
        "historical_unique_flickr_photo_ids": len(historical["photo_ids"]),
        "historical_normalized_caption_keys": len(historical["caption_keys"]),
        "exact_overlap_in_final_selection": 0, "archive_sha256": source_manifest["archive_sha256"],
        "archive_obtained_from": source_manifest["archive_obtained_from"],
        "archive_reused_bytes": archive.stat().st_size, "caption_members": members,
        "terms_url": source_manifest["terms_url"], "terms_sha256": source_manifest["terms_sha256"],
        "annotation_license": source_manifest["annotation_license"],
        "photo_license_catalog": source_manifest["photo_license_catalog"],
        "index_sha256": digest(output / "011a_index.json"),
        "private_selection_sha256": digest(assets / "selected_private.json"),
        "new_image_download_bytes": downloaded, "candidate_jpeg_bytes": inspected_bytes,
        "selection": summary, "selection_wall_seconds": perf_counter() - start,
    })
    print(f"Verified {len(index)} new images, {downloaded} new payload bytes", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("assets", "flickr", "previous", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    select(args.assets, args.flickr, args.previous, args.output)
