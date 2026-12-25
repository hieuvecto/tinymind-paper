"""EXP018F private source verification, disjoint selection and schedule freeze."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from time import perf_counter, sleep
from urllib.parse import quote
from zipfile import ZipFile

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
E = run_path(str(ROOT/"scripts/018e_select.py"))
P, C, read, digest, key, check, dump = (E[k] for k in ("P", "C", "read", "digest", "key", "check", "dump"))
BASE = "revision-withheld"
REV = "2b239befc81b6e3f035ce6bd52f5f4d60f5625f7"
URL = "https://huggingface.co/datasets/nlphuji/flickr30k/resolve/"+REV+"/"
CSV = "395990db603ab8bafd5c7ab2746b22058bb1e75b78b3eb56ad755931364ac137"
ZIP = "2ce2420c0d17f0531deaa89ac657b4d5067ec519da16ff1ea12acbf5619c7391"
SIZE = 4390240817
BLOCK = 8*1024**2


def token(kind, value):
    if kind == "photo":
        return E["token"](kind, value)
    return sha256(f"flickr30k:{kind}:{value}".encode()).hexdigest()


def fetch(url, size, start=None, expected=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{start+size-1}"}
    for attempt in range(6):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                if start is not None:
                    check(response.headers.get("Content-Range") == f"bytes {start}-{start+size-1}/{SIZE}", "range")
                data = response.raw.read(size+1, decode_content=True)
                check(len(data) == size and (not expected or sha256(data).hexdigest() == expected), "payload")
                return data
        except (ValueError, OSError, requests.RequestException) as error:
            if attempt == 5:
                raise RuntimeError(f"Source unavailable or invalid at {start}, {type(error).__name__}, "
                                   f"HTTP {getattr(getattr(error, 'response', None), 'status_code', None)}") from None
            sleep(2**attempt)


def history(args):
    data, members = P["archive_metadata"](args.archive)
    check(members == read(ROOT/"manifests/008a_dataset.json")["verified_caption_members"], "COCO archive")
    official = {s: P["parse_split"](data[s], s) for s in ("train", "val")}
    old, evidence = E["history"](args.flickr, args.selection, official)
    summary = read(ROOT/"manifests/018e_selection.json")
    path = ROOT/"manifests/018e_index.json"
    check(digest(path) == summary["index"] and len(read(path)) == 1000, "018E index")
    photos, annotations, _, _ = official["val"]
    lookup = {E["token"]("image", i): i for i in photos}
    added = {k: set() for k in old}
    for record in read(path):
        i = lookup[record["image"]]
        _, fid = P["official_image"](photos[i], "val")
        caps = sorted((n, t) for n, t in annotations[i] if key(t))
        check(record["photo"] == token("photo", fid) and record["annotations"] ==
              [E["token"]("annotation", n) for n, t in caps[:5]], "018E mapping")
        added["images"].add(i)
        added["photos"].add(fid)
        added["rgb"].add(record["rgb"])
        added["captions"].update(n for n, t in caps)
        added["keys"].update(key(t) for n, t in caps)
    check({k: len(v) for k, v in added.items()} == summary["accepted"], "018E coverage")
    for k in old:
        check(not old[k] & added[k], "018E overlap")
        old[k].update(added[k])
    check(len(old["images"]) == 3912, "COCO coverage")
    evidence.update(coco_images=3912, coco_annotations=len(old["captions"]), gallery_018e=digest(path),
                    coco_archive=P["ARCHIVE_SHA"])
    return old, evidence


def flickr8(args, old, evidence):
    prep = C["PREPARE"]
    splits, files, _ = prep["checked_metadata"](args.flickr)
    selected = read(args.selection)["selected"]
    originals = {Path(x["path"]).name: x["path"] for x in read(args.flickr/"selected_private.json")}
    check(len(originals) == 1100 and len(selected) == 4952 and not originals.keys() & selected.keys(), "draws")
    jobs = [(s, r["file_name"]) for s, rows in splits.items() for r in rows]
    check((originals.keys() | selected.keys()) <= {name for _, name in jobs}, "missing historical ID")
    folder = args.assets/"eight"
    folder.mkdir(exist_ok=True)

    def verify(job):
        split, name = job
        rel = split+"/"+name
        spec = files[rel]
        expected = spec["lfs"]["sha256"]
        path = Path(originals.get(name, selected.get(name, {}).get("path", args.flickr/"images"/rel)))
        if not path.exists():
            path = folder/name
            if not path.exists():
                url = "https://huggingface.co/datasets/intro/flickr8k/resolve/"+prep["FLICKR_REVISION"]+"/"+quote(rel)
                path.write_bytes(fetch(url, spec["size"], expected=expected))
        check(digest(path) == expected and path.stat().st_size == spec["size"], "Flickr8k JPEG")
        rgb = prep["rgb_hash"](path)
        if name in originals or name in selected:
            check(rgb in old["rgb"] and C["photo"](name) in old["photos"], "draw coverage")
        return rgb

    with ThreadPoolExecutor(10) as pool:
        hashes = list(pool.map(verify, jobs))
    photos = {C["photo"](n) for s, n in jobs}
    keys = {key(row[f"caption_{j}"]) for rows in splits.values() for row in rows for j in range(5)}
    old["photos"].update(photos)
    old["rgb"].update(hashes)
    old["keys"].update(keys)
    old["captions"] = {("coco", n) for n in old["captions"]}
    old["captions"].update(("flickr8k", n, j) for _, n in jobs for j in range(5))
    evidence.update(flickr8k_revision=prep["FLICKR_REVISION"], splits={s: len(v) for s, v in splits.items()},
                    verified_jpegs=len(hashes), unique_pixels=len(set(hashes)), unique_photos=len(photos),
                    unique_keys=len(keys), rgb_sequence_sha256=sha256("".join(hashes).encode()).hexdigest(),
                    prior_flickr8k=1100+4952)
    print("Covered all 8000 Flickr8k images and 3912 COCO identities", flush=True)


def metadata(folder, old):
    source = folder/"source.csv"
    if not source.exists():
        source.write_bytes(fetch(URL+"flickr_annotations_30k.csv", 12896305, expected=CSV))
    check(digest(source) == CSV, "Flickr30k CSV")
    with source.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    check(Counter(r["split"] for r in rows) == dict(train=29000, val=1014, test=1000), "split counts")
    pool, files, annotations, rejects = {}, {}, set(), Counter()
    for row in rows:
        name = row["filename"]
        fid = int(Path(name).stem)
        check(name == f"{fid}.jpg" and fid not in files, "Flickr30k filename")
        files[fid] = "flickr30k-images/"+name
        texts, ids = json.loads(row["raw"]), json.loads(row["sentids"])
        tags = {("flickr30k", i) for i in ids}
        check(len(tags) == len(ids) == 5 and not tags & annotations, "sentence identifiers")
        annotations.update(tags)
        keys = {key(t) for t in texts}
        if len(texts) != 5 or "" in keys:
            rejects["invalid"] += 1
        elif fid in old["photos"]:
            rejects["historical_photo"] += 1
        elif keys & old["keys"]:
            rejects["historical_caption"] += 1
        else:
            pool[fid] = (row["split"], texts, ids, keys, tags)
    order = np.random.Generator(np.random.PCG64(61861)).permutation(sorted(pool)).tolist()
    check(len(order) >= 1000, "metadata quota")
    print("Metadata eligible", len(order), dict(rejects), flush=True)
    return pool, files, order, rejects


def sparse_archive(folder, files, order):
    # Read central directory first. Stream the entire object in order for SHA-256,
    # retaining only proposed members and the verified directory on private tmpfs.
    target = folder/"members.zip"
    url = URL+"flickr30k-images.zip"
    tail = fetch(url, BLOCK, SIZE-BLOCK)
    with target.open("wb") as f:
        f.seek(SIZE-BLOCK)
        f.write(tail)
    with ZipFile(target) as archive:
        names = Counter(archive.namelist())
        check(all(names[n] == 1 for n in files.values()), "archive membership")
        check(archive.start_dir >= SIZE-BLOCK, "ZIP directory")
        entries = sorted(archive.infolist(), key=lambda x: x.header_offset)
        extents = {a.filename: (a.header_offset, b.header_offset) for a, b in zip(entries, entries[1:])}
        extents[entries[-1].filename] = (entries[-1].header_offset, archive.start_dir)
    intervals = sorted(extents[files[i]] for i in order[:1200])
    intervals.append((SIZE-BLOCK, SIZE))
    hasher = sha256()
    hashes = {}

    def chunk(offset):
        return fetch(url, min(BLOCK, SIZE-offset), offset)

    with target.open("r+b") as f, ThreadPoolExecutor(8) as pool:
        for begin in range(0, SIZE, BLOCK*8):
            offsets = range(begin, min(begin+BLOCK*8, SIZE), BLOCK)
            for offset, data in zip(offsets, pool.map(chunk, offsets), strict=True):
                hasher.update(data)
                hashes[offset] = sha256(data).digest()
                for a, b in intervals:
                    lo, hi = max(a, offset), min(b, offset+len(data))
                    if lo < hi:
                        f.seek(lo)
                        f.write(data[lo-offset:hi-offset])
            if begin % (BLOCK*64) == 0:
                print("Streamed", min(begin+BLOCK*8, SIZE), "bytes", flush=True)
        check(hasher.hexdigest() == ZIP, "full archive SHA-256")
        f.seek(SIZE-BLOCK)
        check(f.read() == tail, "directory mismatch")
    print("Full Flickr30k ZIP verified", flush=True)

    def restore(fid):
        a, b = extents[files[fid]]
        with target.open("r+b") as f:
            for offset in range(a//BLOCK*BLOCK, b, BLOCK):
                data = chunk(offset)
                check(sha256(data).digest() == hashes[offset], "additional member")
                f.seek(offset)
                f.write(data)
    return target, restore


def collision(candidate, old, seen):
    for group, prefix in ((old, "historical_"), (seen, "within_")):
        for k in ("photos", "rgb", "captions", "keys"):
            if candidate[k] & group[k]:
                return prefix+k


def select(args):
    tick = perf_counter()
    args.assets.mkdir(mode=0o700, exist_ok=True)
    old, evidence = history(args)
    flickr8(args, old, evidence)
    pool, files, order, rejects = metadata(args.assets, old)
    target, restore = sparse_archive(args.assets, files, order)
    seen = {k: set() for k in ("photos", "rgb", "captions", "keys")}
    accepted, splits = {}, Counter()
    with ZipFile(target) as archive:
        for pos, fid in enumerate(order):
            if pos >= 1200:
                restore(fid)
            split, texts, ids, keys, tags = pool[fid]
            path = args.assets/f"{fid}.jpg"
            path.write_bytes(archive.read(files[fid]))
            rgb = P["rgb_hash"](path)
            candidate = dict(photos={fid}, rgb={rgb}, captions=tags, keys=keys)
            reason = collision(candidate, old, seen)
            if reason:
                rejects[reason] += 1
                continue
            for k in seen:
                seen[k].update(candidate[k])
            splits[split] += 1
            accepted[fid] = (dict(image=token("image", fid), photo=token("photo", fid), position=pos,
                                  split=split, jpeg=digest(path), rgb=rgb,
                                  annotations=[token("annotation", i) for i in ids]),
                             dict(path=path.name, captions=texts))
            if len(accepted) == 1000:
                break
    check(len(accepted) == 1000 and all(not v & old[k] for k, v in seen.items()), "quota or overlap")
    public, private = zip(*(accepted[i] for i in sorted(accepted)))
    args.output.mkdir()
    raw = args.assets/"private.json"
    dump(raw, private)
    index = args.output/"018f_index.json"
    dump(index, public)
    dump(args.output/"018f_schedule.json", timing_plan())
    dump(args.output/"018f_selection.json", dict(
        inputs=evidence, dataset="nlphuji/flickr30k", revision=REV, archive=ZIP, archive_bytes=SIZE,
        annotations=CSV, rows=31014, eligible=len(order), proposed=pos+1, reasons=dict(rejects),
        splits=dict(splits), historical={k: len(old[k]) for k in seen}, accepted={k: len(v) for k, v in seen.items()},
        intersections={k: len(old[k] & seen[k]) for k in seen}, index=digest(index), private=digest(raw),
        elapsed_seconds=perf_counter()-tick))
    print("1000 accepted, zero intersections", flush=True)


def timing_plan():
    ids = np.random.Generator(np.random.PCG64(61863)).permutation(1000)[:60].tolist()
    rounds = []
    for r in range(5):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([61863, r+1])))
        pairs = []
        for k in rng.permutation(180).tolist():
            i, j = divmod(k, 3)
            pairs.append([ids[i], 61601+j, 100 if (i+j+r) % 2 == 0 else 75])
        rounds.append(pairs)
    return dict(images=ids, rounds=rounds)


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("archive", "flickr", "selection", "assets", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    select(parser.parse_args())
