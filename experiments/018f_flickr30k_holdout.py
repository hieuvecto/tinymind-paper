"""EXP018F. Locked EXP018E replication on a custom Flickr30k holdout."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import platform
from runpy import run_path
from time import perf_counter, process_time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = run_path(str(ROOT/"experiments/018b_spatial_merge.py"))
P, A, C, D, W, L = (OLD[k] for k in ("P", "A", "C", "D", "W", "L"))
check, read, digest, DRAWS = (OLD[k] for k in ("check", "read", "digest", "DRAWS"))
fingerprint, pixels, encoder, usage = (OLD[k] for k in ("fingerprint", "pixels", "encoder", "usage"))
write, table, prefix = OLD["write"], OLD["table"], OLD["prefix"]

S = run_path(str(ROOT/"scripts/018f_select.py"))
E = run_path(str(ROOT/"experiments/018e_holdout_replication.py"))
score = E["score"]
BASE = S["BASE"]
RATES = (100, 75)
REFERENCE = {r: str(r) for r in RATES}


def frozen(assets, revision):
    for name in ("index", "selection", "schedule"):
        path = f"manifests/018f_{name}.json"
        check((ROOT/path).read_bytes() == L["git"]("show", revision+":"+path), "ledger changed")
    summary = read(ROOT / "manifests/018f_selection.json")
    index = ROOT / "manifests/018f_index.json"
    raw = assets / "private.json"
    check(digest(raw) == summary["private"] and digest(index) == summary["index"], "ledger digest")
    rows = read(index)
    check(len(rows) == 1000 and not any(summary["intersections"].values()), "quota or overlap")
    for field in ("image", "photo", "rgb"):
        check(len({row[field] for row in rows}) == 1000, field)
    paths, texts, keys = [], [], set()
    for row, private in zip(rows, read(raw), strict=True):
        path = assets / private["path"]
        check(digest(path) == row["jpeg"] and S["P"]["rgb_hash"](path) == row["rgb"]
              and S["token"]("image", int(path.stem)) == row["image"], "gallery JPEG")
        caps = private["captions"]
        current = set(map(S["key"], caps))
        check(len(caps) == 5 and "" not in current and not current & keys, "caption overlap")
        keys.update(current)
        texts.extend(caps)
        paths.append(path)
    check(paths == sorted(paths, key=lambda p: int(p.stem)), "gallery order")
    return paths, texts


def archived(name):
    return list(csv.DictReader((ROOT/f"results/018e_{name}.csv").read_text().splitlines()))


def parity(arm, draw, metrics, ranks, hits, pair_hash):
    def selected(name):
        return [r for r in archived(name) if r["rate"] == REFERENCE[arm] and int(r["draw"]) == draw]
    ref, = selected("metrics")
    fit = ref
    groups = selected("groups")
    check([int(r["image"]) for r in groups] == list(range(1000)), "historical order")
    errors = {k: abs(v-float(ref[k])) for k, v in metrics.items()}
    result = dict(arm=arm, draw=draw, errors=errors, training_match=pair_hash == fit["paired_input_sha256"],
                  rank_match=ranks == ref["ranking_sha256"],
                  count_matches=int(np.sum(hits == [int(r["hits"]) for r in groups])))
    check(result["training_match"] and result["rank_match"] and result["count_matches"] == 1000
          and max(errors.values()) <= 1e-12, "reference parity failed")
    return result



def historical(out, train, text, subsets, query, gallery):
    heads, fits, references = {}, {}, []
    for arm in RATES:
        for draw, ids in subsets.items():
            x, y = text[ids], train[arm][ids]
            check(x.shape == y.shape == (3200, 384), "fit shape")
            pair_hash = sha256(x.tobytes()+y.tobytes()).hexdigest()
            tick = perf_counter()
            head = heads[arm, draw] = A["m4"](x, y)
            fits[arm, draw] = (pair_hash, perf_counter()-tick)
            metrics, hits, ranks, _ = score(head, query, gallery[arm])
            references.append(dict(ranking_sha256=ranks, **parity(arm, draw, metrics, ranks, hits, pair_hash)))
    write(out/"018f_parity.json", references)
    print("Verified all six historical rankings, metrics and 6000 counts", flush=True)
    return heads, fits


def inference(groups, rows, images):
    idx = np.random.Generator(np.random.PCG64(61862)).integers(1000, size=(10000, 1000))
    delta = np.stack([groups[75, d].astype(int)-groups[100, d] for d in DRAWS])
    totals = delta.sum(0)
    ci = np.percentile(totals[idx].sum(1)/150, [2.5, 97.5]).tolist()
    times = np.full((2, 60, 5, 3), np.nan)
    for row in rows:
        times[RATES.index(row["rate"]), images.index(row["image"]), row["round"]-1,
              DRAWS.index(row["draw"])] = row["seconds"]
    check(len(rows) == 1800 and np.isfinite(times).all() and times.min() > 0, "incomplete timing")

    def summary(x):
        a, b = [np.percentile(v, [50, 95]).tolist() for v in x]
        return dict(full_seconds=a, reduced_seconds=b, ratio=a[0]/b[0])

    rounds = [summary(times[:, :, i]) for i in range(5)]
    pooled = summary(times)
    idx = np.random.Generator(np.random.PCG64(61864)).integers(60, size=(10000, 60))
    ratios = []
    for batch in np.split(idx, 100):
        a, b = np.median(times[:, batch], axis=(2, 3, 4))
        ratios.extend(a/b)
    return dict(pp=totals.sum()/150, per_draw_pp=(delta.sum(1)/50).tolist(), ci95_pp=ci,
                rounds=rounds, pooled=pooled, cleared=sum(r["ratio"] >= 1.2 for r in rounds),
                ci95_ratio=np.percentile(ratios, [2.5, 97.5]).tolist(),
                **OLD["decisions"](*ci, pooled["ratio"]))


def run(args):
    start, cpu = perf_counter(), process_time()
    out = args.output
    out.mkdir()
    check(os.sched_getaffinity(0) == {0}, "pin main to core zero")
    check(not L["git"]("status", "--porcelain", "--untracked-files=no"), "tracked changes")
    revision = L["git"]("rev-parse", "HEAD").decode().strip()
    new_paths, new_caps = frozen(args.new_assets, revision)
    schedule = read(ROOT/"manifests/018f_schedule.json")
    check(schedule == S["timing_plan"](), "schedule")
    archives = [L["git"]("show", BASE+f":manifests/{n}_SHA256SUMS").decode() for n in ("017a", "018a", "018b", "018e")]
    archives.append(L["git"]("show", revision+":manifests/018f_FROZEN_SHA256SUMS").decode())
    for line in "".join(archives).splitlines():
        expected, name = line.split("  ")
        check(digest(ROOT/name) == expected, name)
    paths, captions = E["frozen"](args.assets, BASE)
    source, _, sp, _, _, ledger, evidence = C["inputs"](args)
    arrays, metadata = D["load_cache"](args.feature_cache, ledger)
    ids = A["A"]["training_order"](60611, 800)
    names = sorted(ledger["selected"])
    draws = {d: D["cohort"](ledger, names, d) for d in DRAWS}
    union = sorted(set().union(*draws.values()))
    positions = {k: i+800 for i, k in enumerate(union)}
    subsets = {d: list(range(800))+[positions[i] for i in indices] for d, indices in draws.items()}
    training = [str(sp[i]) for i in ids]+[ledger["selected"][names[i]]["path"] for i in union]
    check(len(set(training)) == len(training) == 5075, "training union")
    text = C["prefix_features"](source[0][ids], arrays["minilm"], union)
    train = {100: C["prefix_features"](source[1][ids], arrays["dinov2"], union)}
    env = dict(base=BASE, ledger_commit=revision,
               verify_seconds=perf_counter()-start, python=platform.python_version(), system=platform.platform(),
               cpu=next(x for x in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in x),
               versions={k: version(k) for k in ("torch", "transformers", "numpy", "scipy", "pillow", "tokenizers")})
    evidence.update(additions=metadata, gallery=digest(ROOT/"manifests/018e_index.json"),
                    mapping=digest(args.assets/"private.json"), unique_training=len(training),
                    train_text=fingerprint(text), fixed_draws={str(d): A["A"]["fingerprint"](s) for d, s in subsets.items()})
    history = read(ROOT/"results/018e_inputs.json")
    for field in ("train_text", "fixed_draws", "unique_training"):
        check(evidence[field] == history[field], field)
    train[75] = OLD["load"](args.baseline, "train", 75)

    check(evidence["gallery"] == history["new_index"] and evidence["mapping"] == history["new_mapping"],
          "historical ledger")
    for rate in RATES:
        check(fingerprint(train[rate]) == history["train_features"][str(rate)], "training cache")
    torch = W["torch_cpu"]()
    check(torch.get_num_threads() == 1, "threads")

    def encode(caps, name):
        q, env[name] = C["encode_text"](args, range(len(caps)), [{"caption0": t} for t in caps], torch)
        return q.astype(np.float64)

    # Use original routines in fresh directories. Never write to historical paths.
    def extract(images, label):
        dest = out/label
        dest.mkdir()
        tick = perf_counter()
        with torch.inference_mode():
            features = E["extract"](torch, model, processor, images, plans, dest)
        env[label+"_seconds"] = perf_counter()-tick
        (dest/"018e_traces.json").rename(out/f"018f_{label}_traces.json")
        return features

    model, processor = encoder(args.dino)
    plans = {r: OLD["plan"](torch, r) for r in RATES}
    query = encode(captions, "historical_text")
    check(fingerprint(query) == history["new_query"], "historical text")
    gallery = extract(paths, "historical")
    previous = {str(r): fingerprint(gallery[r]) for r in RATES}
    check(previous == history["new_gallery"], "historical features")
    heads, fits = historical(out, train, text, subsets, query, gallery)
    query = encode(new_caps, "new_text")
    features = extract(new_paths, "new")
    env.update(threads=torch.get_num_threads())
    evidence.update(historical_query=history["new_query"], historical_gallery=previous,
                    train_features={r: fingerprint(train[r]) for r in RATES},
                    new_index=digest(ROOT/"manifests/018f_index.json"), new_mapping=digest(args.new_assets/"private.json"),
                    new_query=fingerprint(query), new_gallery={r: fingerprint(features[r]) for r in RATES})
    write(out/"018f_inputs.json", evidence)
    dest = out/"new"
    groups, normalized = E["evaluate"](dest, heads, fits, query, features)
    for name in ("metrics", "groups"):
        (dest/f"018e_{name}.csv").rename(out/f"018f_{name}.csv")
    print("Scored six locked conditions", flush=True)
    tick = perf_counter()
    with torch.inference_mode():
        rows = E["benchmark"](model, processor, new_paths, plans, heads, normalized, schedule, dest)
    (dest/"018e_timings.csv").rename(out/"018f_timings.csv")
    env["benchmark_including_warmup_seconds"] = perf_counter()-tick
    result = inference(groups, rows, schedule["images"])
    write(out/"018f_screen.json", result)
    env.update(usage(start, cpu))
    write(out/"018f_environment.json", env)
    print("Completed", result["overall"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("source-cache", "target-cache", "source-assets", "target-assets", "mobile", "dino",
                 "minilm", "selection", "selection-summary", "feature-cache", "assets", "baseline", "new-assets", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
