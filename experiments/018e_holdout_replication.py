"""EXP018E. Locked replication on a disjoint COCO gallery."""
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

S = run_path(str(ROOT/"scripts/018e_select.py"))
BASE = S["BASE"]
RATES = (100, 75)
REFERENCE = {r: str(r) for r in RATES}


def frozen(assets, revision):
    for name in ("index", "selection", "schedule"):
        path = f"manifests/018e_{name}.json"
        check((ROOT/path).read_bytes() == L["git"]("show", revision+":"+path), "ledger changed")
    summary = read(ROOT / "manifests/018e_selection.json")
    index = ROOT / "manifests/018e_index.json"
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
    check(paths == sorted(paths), "gallery order")
    return paths, texts


def archived(name):
    return list(csv.DictReader((ROOT/f"results/018b_{name}.csv").read_text().splitlines()))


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



def score(head, query, gallery):
    q, g = head.project(query, gallery)
    check(np.isfinite(q).all() and np.isfinite(g).all(), "invalid projection")
    order = A["rank"](q, g)
    relevance = np.repeat(np.eye(1000, dtype=bool), 5, axis=0)
    metrics, hits = L["summarize"](order, relevance)
    check(np.isfinite(list(metrics.values())).all() and hits.shape == (1000,), "scores")
    return metrics, hits, A["A"]["fingerprint"](order), A["unit"](g)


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
    write(out/"018e_parity.json", references)
    print("Verified all six historical rankings, metrics and 6000 counts", flush=True)
    return heads, fits


def evaluate(out, heads, fits, query, galleries):
    rows, counts, groups, normalized = [], [], {}, {}
    for arm in RATES:
        for draw in DRAWS:
            head = heads[arm, draw]
            pair_hash, fit_time = fits[arm, draw]
            tick = perf_counter()
            metrics, hits, ranks, normalized[arm, draw] = score(head, query, galleries[arm])
            score_time = perf_counter()-tick
            groups[arm, draw] = hits
            rows.append(dict(rate=arm, draw=draw, **metrics, ranking_sha256=ranks,
                             paired_input_sha256=pair_hash, fit_seconds=fit_time, score_seconds=score_time,
                             image_head_bytes=head.y_mean.nbytes+head.y_projection.nbytes,
                             text_head_bytes=head.x_mean.nbytes+head.x_projection.nbytes))
            counts.extend(dict(rate=arm, draw=draw, image=i, hits=int(h)) for i, h in enumerate(hits))

            table(out/"018e_metrics.csv", rows)
            table(out/"018e_groups.csv", counts)
    return groups, normalized


def extract(torch, model, processor, paths, plans, out):
    traces, geometry = [], []
    features = {r: np.empty((1000, 384)) for r in RATES}
    for i, path in enumerate(paths):
        x = pixels(processor, [path])
        h = prefix(model, x)
        if i < 3:
            geometry.append(OLD["geometry"](torch, model, x))
        for rate in RATES:
            z = OLD["suffix"](model, h, plans[rate])
            if i < 3:
                trace = OLD["trace"](torch, model, x, rate, plans[rate])
                error = (z-OLD["standalone"](model, x, plans[rate])).abs().max().item()
                check(error <= 1e-6, "standalone parity")
                traces.append(dict(image=i, shared_error=error, **trace))
            features[rate][i] = z[0].numpy()
        if (i+1) % 200 == 0:
            print(i+1, "images encoded", flush=True)
    write(out/"018e_traces.json", dict(geometry=geometry, traces=traces))
    return features


def benchmark(model, processor, paths, plans, heads, normalized, schedule, out):
    check(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()), "residual hooks")
    standalone = OLD["standalone"]
    def ingest(image, draw, rate):
        head = heads[rate, draw]
        tick = perf_counter()
        z = standalone(model, pixels(processor, [paths[image]]), plans[rate])
        vector = z[0].numpy().astype(np.float64)
        projected = W["unit1"]((vector-head.y_mean) @ head.y_projection)
        seconds = perf_counter()-tick
        error = float(np.max(np.abs(projected-normalized[rate, draw][image])))
        check(error <= 1e-6 and 0 < seconds < np.inf, "invalid timed projection")
        return seconds, error


    rows = []
    for r, pairs in enumerate(schedule["rounds"], 1):
        for image, draw in zip(schedule["images"][:3], DRAWS, strict=True):
            for rate in RATES:
                ingest(image, draw, rate)
        for image, draw, first in pairs:
            for position, rate in enumerate((first, 175-first)):
                seconds, error = ingest(image, draw, rate)
                rows.append(dict(round=r, image=image, draw=draw, position=position, rate=rate,
                                 seconds=seconds, projection_max_abs=error))
        table(out/"018e_timings.csv", rows)
        print("Completed round", r, flush=True)
    return rows


def inference(groups, rows, images):
    idx = np.random.Generator(np.random.PCG64(61852)).integers(1000, size=(10000, 1000))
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
    idx = np.random.Generator(np.random.PCG64(61854)).integers(60, size=(10000, 60))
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
    schedule = read(ROOT/"manifests/018e_schedule.json")
    check(schedule == S["timing_plan"](), "schedule")
    archives = [L["git"]("show", BASE+f":manifests/{n}_SHA256SUMS").decode() for n in ("017a", "018a", "018b")]
    archives.append(L["git"]("show", revision+":manifests/018e_FROZEN_SHA256SUMS").decode())
    for line in "".join(archives).splitlines():
        expected, name = line.split("  ")
        check(digest(ROOT/name) == expected, name)
    paths, captions = P["frozen"](args.assets, BASE)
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
    evidence.update(additions=metadata, gallery=digest(ROOT/"manifests/017a_index.json"),
                    mapping=digest(args.assets/"private.json"), unique_training=len(training),
                    train_text=fingerprint(text), fixed_draws={str(d): A["A"]["fingerprint"](s) for d, s in subsets.items()})
    history = read(ROOT/"results/018b_inputs.json")
    for field in ("train_text", "fixed_draws", "gallery", "mapping", "unique_training"):
        check(evidence[field] == history[field], field)
    train[75] = OLD["load"](args.baseline, "train", 75)
    gallery = {a: OLD["load"](args.baseline, "gallery", int(r)) for a, r in REFERENCE.items()}
    for arm, rate in REFERENCE.items():
        check(fingerprint(train[arm]) == history["train_features"][rate] and
              fingerprint(gallery[arm]) == history["gallery_features"][rate], "baseline cache mismatch")

    torch = W["torch_cpu"]()
    check(torch.get_num_threads() == 1, "threads")

    def encode(caps, name):
        q, env[name] = C["encode_text"](args, range(len(caps)), [{"caption0": t} for t in caps], torch)
        return q.astype(np.float64)

    query = encode(captions, "historical_text")
    check(fingerprint(query) == history["query"], "historical text")
    heads, fits = historical(out, train, text, subsets, query, gallery)
    query = encode(new_caps, "new_text")
    model, processor = encoder(args.dino)
    plans = {r: OLD["plan"](torch, r) for r in RATES}
    tick = perf_counter()
    with torch.inference_mode():
        features = extract(torch, model, processor, new_paths, plans, out)
    env.update(extraction_seconds=perf_counter()-tick, threads=torch.get_num_threads())
    evidence.update(historical_query=history["query"], train_features={r: fingerprint(train[r]) for r in RATES},
                    new_index=digest(ROOT/"manifests/018e_index.json"), new_mapping=digest(args.new_assets/"private.json"),
                    new_query=fingerprint(query), new_gallery={r: fingerprint(features[r]) for r in RATES})
    write(out/"018e_inputs.json", evidence)
    groups, normalized = evaluate(out, heads, fits, query, features)
    print("Scored six locked conditions", flush=True)
    tick = perf_counter()
    with torch.inference_mode():
        rows = benchmark(model, processor, new_paths, plans, heads, normalized, schedule, out)
    env["benchmark_including_warmup_seconds"] = perf_counter()-tick
    result = inference(groups, rows, schedule["images"])
    write(out/"018e_screen.json", result)
    env.update(usage(start, cpu))
    write(out/"018e_environment.json", env)
    print("Completed", result["overall"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("source-cache", "target-cache", "source-assets", "target-assets", "mobile", "dino",
                 "minilm", "selection", "selection-summary", "feature-cache", "assets", "baseline", "new-assets", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
