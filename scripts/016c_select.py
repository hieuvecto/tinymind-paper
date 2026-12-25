"""Verify pinned inputs and lock EXP016C budgets before encoding or scoring."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
from runpy import run_path
import subprocess
from threading import local
from time import perf_counter, sleep
from urllib.parse import quote
from zipfile import ZipFile

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = "revision-withheld"
PREPARE = run_path(str(ROOT / "scripts/006a_prepare_inputs.py"))
SEEDS = (61601, 61602, 61603)
BUDGETS = (800, 1600, 3200, 4800)
SESSIONS = local()
CAP = 1610612736


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def historical(path):
    raw = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASE}:{path}"])
    return json.loads(raw), sha256(raw).hexdigest()


def dump(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def caption(text):
    return PREPARE["caption_key"](text)


def photo(name):
    return int(Path(name).stem.split("_", 1)[0])


def forbidden(data, rows, archive):
    evidence, coverage = {}, {}
    blocked = defaultdict(set)
    historical_archive_hash = hash_file(archive)
    for protocol, ipath, mpath, hash_key in (
        ("006a", "cache/006a/006a_index.json", "manifests/006a_dataset_manifest.json", "image_and_caption_index_sha256"),
        ("008a", "cache/008a/008a_index.json", "manifests/008a_dataset.json", "index_sha256"),
        ("011a", "cache/011a/011a_index.json", "manifests/011a_dataset.json", "index_sha256"),
        ("015b", "manifests/015b_index.json", "manifests/015b_selection_manifest.json", "index_sha256"),
    ):
        index, i_hash = historical(ipath)
        manifest, m_hash = historical(mpath)
        if manifest[hash_key] != i_hash:
            raise ValueError(f"Historical ledger hash mismatch for EXP{protocol.upper()}")
        evidence.update({ipath: i_hash, mpath: m_hash})
        blocked["RGB"].update(r["decoded_rgb_sha256"] for r in index)
        blocked["JPEG"].update(r["file_sha256"] for r in index)
        if protocol == "006a":
            selection = data / "selected_private.json"
            if hash_file(selection) != manifest["private_selection_sha256"]:
                raise ValueError("Historical Flickr8k private selection hash mismatch")
            private = json.loads(selection.read_bytes())
            for r, item in zip(index, private, strict=True):
                filename = Path(item["path"]).name
                if sha256(filename.encode()).hexdigest() != r["source_id_sha256"]:
                    raise ValueError("Historical Flickr8k photo order mismatch")
                blocked["ID"].add(filename)
                blocked["photo"].add(photo(filename))
                blocked["caption"].update(caption(c) for c in item["captions"])
            coverage[protocol] = {"images": len(index), "captions": len(index)*5}
        else:
            if historical_archive_hash != manifest["archive_sha256"]:
                raise ValueError(f"Annotation archive mismatch for EXP{protocol.upper()}")
            desired = {}
            for r in index:
                blocked["photo"].add(int(r["flickr_photo_id"]))
                for ident in r["caption_ids"]:
                    if ident in desired:
                        raise ValueError("Repeated caption identity in historical COCO ledger")
                    desired[ident] = r["coco_image_id"]
            with ZipFile(archive) as raw:
                for split in ("train", "val"):
                    annotations = json.loads(raw.read(f"annotations/captions_{split}2017.json"))["annotations"]
                    for annotation in annotations:
                        if annotation["id"] in desired:
                            if desired.pop(annotation["id"]) != annotation["image_id"]:
                                raise ValueError("Historical COCO caption member mismatch")
                            blocked["caption"].add(caption(annotation["caption"]))
            if desired:
                raise ValueError("Historical COCO caption coverage incomplete")
            coverage[protocol] = {"images": len(index), "captions": sum(len(r["caption_ids"]) for r in index)}
    evidence["COCO_annotation_archive"] = historical_archive_hash
    for row in (*rows["dev"], *rows["test"]):
        filename = row["file_name"]
        blocked["ID"].add(filename)
        blocked["photo"].add(photo(filename))
        blocked["caption"].update(caption(row[f"caption_{i}"]) for i in range(5))
    return blocked, coverage, evidence


def filter_metadata(row, sha, blocked):
    filename = row["file_name"]
    normalized = [caption(row[f"caption_{i}"]) for i in range(5)]
    if not all(normalized):
        return "empty_caption"
    for key, value in (("ID", filename), ("photo", photo(filename)), ("JPEG", sha)):
        if value in blocked[key]:
            return f"duplicate_{key}"
    if any(value in blocked["caption"] for value in normalized):
        return "duplicate_caption"
    return None


def choose(rows, count, seed):
    sorted_ids = sorted(rows)
    rng = np.random.Generator(np.random.PCG64(seed))
    return [sorted_ids[i] for i in rng.permutation(len(sorted_ids))[:count]]


def download(row, spec, data, destination):
    filename = row["file_name"]
    existing = data / "images/train" / filename
    path = destination / filename
    expected = spec["lfs"]["sha256"]
    for candidate in (existing, path):
        if candidate.is_file():
            if candidate.stat().st_size != spec["size"] or hash_file(candidate) != expected:
                raise ValueError("Local pinned JPEG payload mismatch")
            return PREPARE["rgb_hash"](candidate), str(candidate), 0
    if not hasattr(SESSIONS, "http"):
        SESSIONS.http = requests.Session()
    url = f"https://huggingface.co/datasets/intro/flickr8k/resolve/{PREPARE['FLICKR_REVISION']}/train/{quote(filename)}"
    for attempt in range(6):
        delay = 2 ** attempt
        try:
            with SESSIONS.http.get(url, timeout=(15, 30), stream=True) as response:
                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        delay = max(delay, int(retry_after))
                response.raise_for_status()
                payload = response.raw.read(spec["size"] + 1, decode_content=True)
                if len(payload) != spec["size"] or sha256(payload).hexdigest() != expected:
                    raise ValueError("Unexpected pinned JPEG payload")
            path.write_bytes(payload)
            return PREPARE["rgb_hash"](path), str(path), len(payload)
        except (OSError, requests.RequestException, ValueError) as exc:
            if attempt == 5 or (isinstance(exc, requests.HTTPError) and
                                exc.response.status_code in {401, 403, 404} and attempt >= 2):
                code = exc.response.status_code if isinstance(exc, requests.HTTPError) else type(exc).__name__
                identity = sha256(filename.encode()).hexdigest()[:12]
                raise RuntimeError(f"Pinned JPEG unavailable: id_hash={identity}, reason={code}") from None
            sleep(delay)


def select(args):
    started = perf_counter()
    args.private.mkdir(parents=True, exist_ok=True, mode=0o700)
    images = args.private / "images"
    images.mkdir(exist_ok=True, mode=0o700)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest, _ = historical("manifests/006a_dataset_manifest.json")
    public = args.flickr_assets / "provenance/flickr8k.json"
    if hash_file(public) != manifest["published_repository_metadata_sha256"]:
        raise ValueError("Pinned Hugging Face tree metadata differs")
    official, spec, verified = PREPARE["checked_metadata"](args.flickr_assets)
    blocked, coverage, evidence = forbidden(args.flickr_assets, official, args.annotations)
    blocked["JPEG"].update(spec[f"{split}/{row['file_name']}"]["lfs"]["sha256"]
                           for split in ("dev", "test") for row in official[split])
    initial = Counter()
    candidates = []
    for row in official["train"]:
        file_spec = spec[f"train/{row['file_name']}"]
        reason = filter_metadata(row, file_spec["lfs"]["sha256"], blocked)
        if reason:
            initial[reason] += 1
        else:
            candidates.append((row, file_spec))
    payload = sum(fs["size"] for _, fs in candidates)
    if payload > CAP:
        raise ValueError("Candidate JPEG payload exceeds registered storage ceiling")
    snapshot = {"historical_coverage": coverage, "historical_input_sha256": evidence,
                "official_files": verified, "official_counts": {k: len(v) for k, v in official.items()},
                "official_dev_test_checks": "2,000 IDs, 10,000 captions and pinned JPEG digests; historical RGB for 300",
                "metadata_exclusions": dict(initial), "metadata_candidates": len(candidates),
                "candidate_JPEG_bytes": payload, "published_tree_sha256": hash_file(public)}
    dump(args.output / "016c_eligibility_preflight.json", snapshot)
    print(f"Verified ledgers and split metadata. {len(candidates)} RGB candidates, {payload} pinned JPEG bytes.", flush=True)
    eligible, rejected = {}, Counter()
    received = 0
    executor = ThreadPoolExecutor(max_workers=24)
    try:
        downloads = executor.map(lambda item: download(*item, args.flickr_assets, images), candidates)
        for number, ((row, fs), (rgb, path, size)) in enumerate(zip(candidates, downloads, strict=True), 1):
            received += size
            filename = row["file_name"]
            jpg = fs["lfs"]["sha256"]
            reason = filter_metadata(row, jpg, blocked)
            if reason is None and rgb in blocked["RGB"]:
                reason = "duplicate_RGB"
            if reason:
                rejected[reason] += 1
            else:
                text = [row[f"caption_{i}"] for i in range(5)]
                eligible[filename] = {"path": path, "file_sha256": jpg, "decoded_rgb_sha256": rgb, "caption0": text[0]}
                for key, value in (("ID", filename), ("photo", photo(filename)), ("JPEG", jpg), ("RGB", rgb)):
                    blocked[key].add(value)
                blocked["caption"].update(map(caption, text))
            if number % 500 == 0:
                print(f"Verified {number}/{len(candidates)} candidate JPEG identities", flush=True)
    except Exception as exc:
        dump(args.output / "016c_selection_failure.json", {"status": "BLOCKED", "failure_type": type(exc).__name__,
             "detail": str(exc), "verified_payload_bytes_before_failure": received})
        raise
    finally:
        executor.shutdown(cancel_futures=True)
    feasible = [n for n in BUDGETS if n - 800 <= len(eligible)]
    orders = {str(seed): choose(eligible, max(feasible)-800, seed) for seed in SEEDS}
    selected = set().union(*map(set, orders.values()))
    ledger = args.private / "selection.json"
    dump(ledger, {"eligible_sorted": sorted(eligible), "orders": orders, "budgets": feasible,
                  "selected": {k: eligible[k] for k in sorted(selected)}})
    digest = hash_file(ledger)
    snapshot.update({"after_RGB_and_dedup_exclusions": dict(rejected), "eligible_additions": len(eligible),
                     "selected_unique_additions": len(selected), "feasible_budgets": feasible,
                     "skipped_budgets": {n: "Insufficient verified eligible additions" for n in BUDGETS if n not in feasible},
                     "downloaded_bytes": received, "elapsed_seconds": perf_counter()-started,
                     "private_selection_sha256": digest,
                     "selected_payload_ledger_sha256": sha256(json.dumps(
                         [(name, eligible[name]["file_sha256"], eligible[name]["decoded_rgb_sha256"])
                          for name in sorted(selected)], separators=(",", ":")).encode()).hexdigest(),
                     "draw_sha256": {seed: sha256("\n".join(order).encode()).hexdigest() for seed, order in orders.items()}})
    dump(args.output / "016c_selection.json", snapshot)
    print(f"Locked {len(eligible)} eligible additions, {len(selected)} unique selected, budgets {feasible}; SHA-256 {digest}", flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for option in ("flickr-assets", "annotations", "private", "output"):
        p.add_argument(f"--{option}", required=True, type=lambda x: Path(x).resolve())
    select(p.parse_args())
