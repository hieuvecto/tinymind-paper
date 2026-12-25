"""EXP018E. Extend the historical identity exclusions and freeze timing schedules."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from runpy import run_path
import subprocess
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "revision-withheld"
S = run_path(str(ROOT/"scripts/017a_select.py"))
B, P, C, read, digest, token, key, check, overlap = (
    S[k] for k in ("B", "P", "C", "read", "digest", "token", "key", "check", "overlap"))


def pinned(name):
    data = subprocess.check_output(["git", "-C", str(ROOT), "show", BASE+":"+name])
    check(data == (ROOT/name).read_bytes(), name)
    return json.loads(data)


def history(flickr, selection, official):
    old, evidence = S["history"](flickr, selection, official)
    rows = pinned("manifests/017a_index.json")
    frozen = pinned("manifests/017a_selection.json")
    check(digest(ROOT/"manifests/017a_index.json") == frozen["index"] and len(rows) == 1000, "017A index")
    photos, annotations, licenses, _ = official["val"]
    lookup = {token("image", i): i for i in photos}
    added = {k: set() for k in old}
    for record in rows:
        i = lookup[record["image"]]
        photo = photos[i]
        url, fid = P["official_image"](photo, "val")
        caps = sorted((n, t) for n, t in annotations[i] if key(t))
        keys = {key(t) for n, t in caps}
        task = (None, photo, url, fid, caps, keys)
        check(record["photo"] == token("photo", fid) and record["license"] == photo["license"] and
              record["annotations"] == [token("annotation", n) for n, _ in caps[:5]], "017A official mapping")
        check(not overlap(task, added) and not overlap(task, old), "017A duplicate")
        added["images"].add(i)
        added["photos"].add(fid)
        added["rgb"].add(record["rgb"])
        added["captions"].update(n for n, _ in caps)
        added["keys"].update(keys)
    check({k: len(v) for k, v in added.items()} == frozen["accepted"], "017A incomplete")
    for k in added:
        check(not added[k] & old[k], "historical duplicate")
        old[k].update(added[k])
    previous = pinned("results/018b_inputs.json")
    for study in ("018a", "018b", "018c", "018d"):
        path = f"results/{study}_inputs.json"
        data = pinned(path)
        check(data["gallery"] == frozen["index"] and data["mapping"] == frozen["private"] and
              data["fixed_draws"] == previous["fixed_draws"] and data["unique_training"] == 5075 and
              data["selection_ledger_sha256"] == digest(selection), "uncovered cohort "+study)
        evidence[path] = digest(ROOT/path)
    evidence.update(gallery_017a=frozen["index"], added_017a=frozen["accepted"])
    return old, evidence


def timing_plan():
    ids = np.random.Generator(np.random.PCG64(61853)).permutation(1000)[:60].tolist()
    rounds = []
    for r in range(5):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([61853, r+1])))
        pairs = []
        for k in rng.permutation(180).tolist():
            i, j = divmod(k, 3)
            pairs.append([ids[i], 61601+j, 100 if (i+j+r) % 2 == 0 else 75])
        rounds.append(pairs)
    return dict(images=ids, rounds=rounds)


def dump(path, obj):
    with path.open("x") as f:
        f.write(json.dumps(obj, separators=(",", ":"), allow_nan=False)+"\n")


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
    order = np.random.Generator(np.random.PCG64(61851)).permutation(sorted(pool)).tolist()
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
    dump(args.output / "018e_schedule.json", timing_plan())
    raw = args.assets / "private.json"
    dump(raw, private)
    index = args.output / "018e_index.json"
    dump(index, public)
    dump(args.output / "018e_selection.json", dict(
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
