"""EXP017A official COCO acquisition. No feature extraction."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from time import perf_counter
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B = run_path(str(ROOT / "scripts/015b_select.py"))
C = run_path(str(ROOT / "scripts/016c_select.py"))
P = B["PRIOR"]
read, digest, key = (B[k] for k in ("read", "digest", "caption_key"))


def token(kind, value):
    return sha256(f"017a:{kind}:{value}".encode()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def history(flickr, selection, official):
    old, evidence = B["historical"](flickr, official)
    index = ROOT / "manifests/015b_index.json"
    check(digest(index) == read(ROOT / "manifests/015b_selection_manifest.json")["index_sha256"], "015B index")
    evidence["015b"] = digest(index)
    photos, annotations, licenses, _ = official["val"]
    for row in read(index):
        ident = row["coco_image_id"]
        url, fid = P["official_image"](photos[ident], "val")
        caps = sorted((i, t) for i, t in annotations[ident] if key(t))
        check(ident not in old["images"] and url == row["coco_url"] and fid == row["flickr_photo_id"]
              and row["caption_ids"] == [i for i, _ in caps[:5]], "015B membership")
        old["images"].add(ident)
        old["photos"].add(fid)
        old["rgb"].add(row["decoded_rgb_sha256"])
        old["captions"].update(i for i, _ in caps)
        old["keys"].update(key(t) for _, t in caps)
    summary = read(ROOT / "results/016c_selection.json")
    check(digest(selection) == summary["private_selection_sha256"], "016C ledger")
    check(digest(flickr / "provenance/flickr8k.json") == summary["published_tree_sha256"], "Flickr tree")
    data, specs, verified = C["PREPARE"]["checked_metadata"](flickr)
    records = {r["file_name"]: r for r in data["train"]}
    ledger = read(selection)
    for draw, names in ledger["orders"].items():
        check(sha256("\n".join(names).encode()).hexdigest() == summary["draw_sha256"][draw], "draw")
    union = set().union(*ledger["orders"].values())
    check(union == set(ledger["selected"]) and len(union) == 4952, "training union")
    for name in union:
        rec = ledger["selected"][name]
        check(rec["file_sha256"] == specs["train/"+name]["lfs"]["sha256"] and
              rec["caption0"] == records[name]["caption_0"], "Flickr member")
        old["photos"].add(C["photo"](name))
        old["rgb"].add(rec["decoded_rgb_sha256"])
        old["keys"].update(key(records[name][f"caption_{i}"]) for i in range(5))
    evidence.update(training_ledger=digest(selection), draws=summary["draw_sha256"], flickr=verified)
    check(len(old["images"]) == 1912, "historical coverage")
    return old, evidence


def overlap(task, excluded):
    _, row, _, fid, caps, keys = task
    if row["id"] in excluded["images"] or fid in excluded["photos"]:
        return "image_or_photo"
    if any(i in excluded["captions"] for i, _ in caps):
        return "annotation"
    if keys & excluded["keys"]:
        return "caption"


def select(args):
    start = perf_counter()
    args.output.mkdir()
    args.assets.mkdir(mode=0o700)
    data, members = P["archive_metadata"](args.archive)
    check(members == read(ROOT / "manifests/008a_dataset.json")["verified_caption_members"], "archive")
    official = {s: P["parse_split"](data[s], s) for s in ("train", "val")}
    del data
    old, evidence = history(args.flickr, args.selection, official)
    photos, annotations, licenses, _ = official["val"]
    pool, rejects, accepted = {}, [], {}
    seen = {k: set() for k in old}

    def reject(i, reason):
        rejects.append([token("image", i), reason])

    for i, row in sorted(photos.items()):
        caps = sorted((n, t) for n, t in annotations[i] if key(t))
        if len(caps) < 5 or not licenses.get(row["license"], {}).get("url"):
            reject(i, "captions_or_license")
            continue
        try:
            url, fid = P["official_image"](row, "val")
        except ValueError:
            reject(i, "source")
            continue
        task = (None, row, url, fid, caps, {key(t) for _, t in caps})
        reason = overlap(task, old)
        if reason:
            reject(i, "historical_"+reason)
        else:
            pool[i] = task
    order = np.random.Generator(np.random.PCG64(61701)).permutation(sorted(pool)).tolist()
    offset = inspected = streak = 0
    with ThreadPoolExecutor(12) as workers:
        while len(accepted) < 1000:
            check(offset < len(order) and perf_counter()-start < 1800, "quota or selection timeout")
            ids = order[offset:offset+min(24, 1000-len(accepted))]
            views = workers.map(lambda i: B["fetch"](pool[i], args.assets), ids)
            for i, (result, error) in zip(ids, views, strict=True):
                offset += 1
                if error:
                    reject(i, "fetch_"+error)
                    streak += 1
                    check(streak < 24, "24 consecutive fetch failures")
                    continue
                streak = 0
                file, jpg, rgb, _ = result
                inspected += file.stat().st_size
                check(inspected <= B["CAP"], "byte ceiling")
                _, row, url, fid, caps, keys = pool[i]
                reason = overlap(pool[i], seen)
                if rgb in old["rgb"] or rgb in seen["rgb"]:
                    reason = "RGB"
                if reason:
                    reject(i, reason)
                    continue
                seen["images"].add(i)
                seen["photos"].add(fid)
                seen["rgb"].add(rgb)
                seen["keys"].update(keys)
                seen["captions"].update(n for n, _ in caps)
                accepted[i] = (dict(image=token("image", i), photo=token("photo", fid), position=offset-1,
                                    license=row["license"], jpeg=jpg, rgb=rgb,
                                    annotations=[token("annotation", n) for n, _ in caps[:5]]),
                               dict(path=str(file.relative_to(args.assets)), captions=[t for _, t in caps[:5]]))
            print(len(accepted), "accepted,", len(rejects), "rejected", flush=True)
    check(all(not seen[k] & old[k] for k in old), "overlap")
    public, private = zip(*(accepted[i] for i in sorted(accepted)))
    raw = args.assets / "private.json"
    C["dump"](raw, private)
    index = args.output / "017a_index.json"
    C["dump"](index, public)
    C["dump"](args.output / "017a_selection.json", dict(
        inputs=evidence, archive=P["ARCHIVE_SHA"], members=members, eligible=len(pool), inspected_bytes=inspected,
        proposed=offset, rejected=rejects, reasons=dict(Counter(reason for _, reason in rejects)),
        historical={k: len(v) for k, v in old.items()}, accepted={k: len(v) for k, v in seen.items()},
        intersections={k: len(old[k] & seen[k]) for k in seen}, index=digest(index), private=digest(raw),
        elapsed_seconds=perf_counter()-start))


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("archive", "flickr", "selection", "assets", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    select(parser.parse_args())
