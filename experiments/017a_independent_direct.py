"""Offline, single-pass direct retrieval on the frozen EXP017A gallery."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from resource import getrusage, RUSAGE_SELF
from runpy import run_path
from time import perf_counter, process_time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = run_path(str(ROOT / "experiments/016d_backbone_swap.py"))
S = run_path(str(ROOT / "scripts/017a_select.py"))
check, digest, read = (S[k] for k in ("check", "digest", "read"))
C, A, W, L, H = (D[k] for k in ("C", "A", "W", "L", "H"))
ARMS = ("Small", "Large", "DINO")
DRAWS = D["DRAWS"]
BASE = "revision-withheld"


def frozen(assets, revision):
    for name in ("index", "selection"):
        path = f"manifests/017a_{name}.json"
        check((ROOT/path).read_bytes() == L["git"]("show", revision+":"+path), "ledger changed")
    summary = read(ROOT / "manifests/017a_selection.json")
    index = ROOT / "manifests/017a_index.json"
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


def decision(estimate, lo, hi):
    check(np.isfinite([estimate, lo, hi]).all() and lo <= hi, "invalid interval")
    return "PASS" if estimate >= 2 and lo > 0 else "FAIL" if hi < 2 else "INCONCLUSIVE"


def inference(groups):
    indices = np.random.Generator(np.random.PCG64(61702)).integers(0, 1000, (10000, 1000))
    results = {}
    for left, right in (("Large", "Small"), ("Large", "DINO"), ("Small", "DINO")):
        differences = np.stack([groups[left, d]-groups[right, d] for d in DRAWS])
        check(differences.shape == (3, 1000), "cluster shape")
        totals = differences.sum(0)
        boot = totals[indices].sum(1) / 150
        point = totals.sum() / 150
        results[left+"-"+right] = dict(pp=point, per_draw_pp=(differences.sum(1)/50).tolist(),
                                        ci95_pp=np.percentile(boot, [2.5, 97.5]).tolist())
    main = results["Large-Small"]
    results["decision"] = decision(main["pp"], *main["ci95_pp"])
    return results


def schedule():
    ids = np.random.Generator(np.random.PCG64(61703)).permutation(1000)[:60]
    for i, image in enumerate(ids):
        for j, draw in enumerate(DRAWS):
            for position in range(3):
                yield int(image), draw, position, ARMS[(i+j+position) % 3]


def benchmark(torch, models, heads, paths, galleries):
    def ingest(arm, draw, i):
        head = heads[arm, draw]
        start = perf_counter()
        image = models[arm][1](W["rgb"](paths[i])).astype(np.float64)
        vector = W["unit1"]((image-head.y_mean) @ head.y_projection)
        elapsed = perf_counter()-start
        check(np.allclose(vector, galleries[arm, draw][i], atol=1e-10, rtol=0), "projection differs")
        return elapsed

    rows = []
    with torch.inference_mode():
        for arm in ARMS:
            for i in range(3):
                ingest(arm, DRAWS[i], i)
        for image, draw, position, arm in schedule():
            rows.append(dict(image=image, draw=draw, position=position, arm=arm, seconds=ingest(arm, draw, image)))
    return rows


def references():
    def table(name):
        return csv.DictReader(L["git"]("show", BASE+":results/016d_"+name+".csv").decode().splitlines())
    metrics = {(r["arm"], int(r["draw"])): r for r in table("metrics")}
    groups = {}
    for row in table("groups"):
        key = row["arm"], int(row["draw"])
        counts = groups.setdefault(key, [])
        check(len(counts) == int(row["image_ordinal"]), "historical group order")
        counts.append(int(row["hits_at_1"]))
    return metrics, groups


def run(args):
    started, cpu = perf_counter(), process_time()
    out = args.output
    out.mkdir()
    revision = L["git"]("rev-parse", "HEAD").decode().strip()
    check(not L["git"]("status", "--porcelain", "--untracked-files=no"), "tracked changes")
    check(len(os.sched_getaffinity(0)) == 1, "pin one CPU")
    paths, texts = frozen(args.assets, revision)
    source, target, sp, gp, positives, ledger, evidence = C["inputs"](args)
    arrays, meta = D["load_cache"](args.feature_cache, ledger)
    costs = json.loads(L["git"]("show", BASE+":results/016d_cost.json"))
    check(digest(args.large) == D["WORKER"]["LARGE_HASH"] and
          digest(args.large_cache) == costs["large_cache_sha256"], "Large assets")
    evidence.update(ledger_commit=revision, additions=meta, large=digest(args.large),
                    large_features=digest(args.large_cache), gallery=digest(ROOT / "manifests/017a_index.json"))
    A["write_json"](out/"017a_inputs.json", evidence)
    timing = dict(verify_seconds=perf_counter()-started)
    torch = W["torch_cpu"]()
    ids = A["A"]["training_order"](60611, 800)
    source_paths = [sp[i] for i in ids]
    names = sorted(ledger["selected"])
    subsets = {d: D["cohort"](ledger, names, d) for d in DRAWS}
    union = sorted(set().union(*subsets.values()))
    lookup = {k: i for i, k in enumerate(union)}
    added = dict(Small=arrays["mobilenet"], Large=np.load(args.large_cache), DINO=arrays["dinov2"])
    check(added["Large"].shape == (len(union), 960), "Large cache order")
    ref = references()
    heads, models, parity, fits = {}, {}, [], []
    loaders = ((W["mobile"], args.mobile), (D["WORKER"]["large"], args.large), (W["dino"], args.dino))
    for arm, (load, checkpoint) in zip(ARMS, loaders, strict=True):
        tick = perf_counter()
        model, encode, prep = models[arm] = load(checkpoint)
        state = sum(v.numel()*v.element_size() for v in model.state_dict().values())
        prefix = source[1][ids] if arm == "DINO" else C["mobile_features"](encode, source_paths, torch)
        if arm != "DINO":
            historical = C["mobile_features"](encode, gp, torch)
        timing[arm+"_setup_and_prefix_seconds"] = perf_counter()-tick
        for draw, subset in subsets.items():
            places = [lookup[k] for k in subset] if arm == "Large" else subset
            x = C["prefix_features"](source[0][ids], arrays["minilm"], subset)
            y = C["prefix_features"](prefix, added[arm], places)
            tick = perf_counter()
            head = heads[arm, draw] = A["m4"](x, y)
            elapsed = perf_counter()-tick
            size = head.y_mean.nbytes + head.y_projection.nbytes
            fits.append(dict(arm=arm, draw=draw, fit_seconds=elapsed, state_bytes=state,
                             metadata_bytes=len(prep), projection_bytes=size, deployment_bytes=state+len(prep)+size,
                             text_head_bytes=head.x_mean.nbytes+head.x_projection.nbytes,
                             paired_input_sha256=sha256(x.tobytes()+y.tobytes()).hexdigest()))
            if arm != "DINO":
                rank = A["rank"](*head.project(target[0], historical))
                parity.extend(D["parity"]((arm+"_D", draw), rank, positives, *ref))
        if arm != "DINO":
            A["write_rows"](out/"017a_parity.csv", parity)
            check(all(r["groups_match"] and r["ranking_sha256_match"] and r["absolute_error"] <= 1e-12
                      for r in parity), "EXP016D parity failed")
            print(arm, "historical parity passed", flush=True)
    check(len(parity) == 36, "incomplete parity")
    A["write_rows"](out/"017a_fits.csv", fits)
    tick = perf_counter()
    text, timing["MiniLM"] = C["encode_text"](args, range(len(texts)), [{"caption0": t} for t in texts], torch)
    text = text.astype(np.float64)
    timing["text_seconds"] = perf_counter()-tick
    # No caption key spans two images, verified by frozen().
    relevance = np.repeat(np.eye(1000, dtype=bool), 5, axis=0)
    groups, galleries, rows, counts = {}, {}, [], []
    features = {"text": sha256(text.tobytes()).hexdigest()}
    for arm in ARMS:
        tick = perf_counter()
        images = C["mobile_features"](models[arm][1], paths, torch)
        timing[arm+"_gallery_seconds"] = perf_counter()-tick
        features[arm] = sha256(images.tobytes()).hexdigest()
        for draw in DRAWS:
            tick = perf_counter()
            q, y = heads[arm, draw].project(text, images)
            galleries[arm, draw] = A["unit"](y)
            rank = A["rank"](q, y)
            stats, hits = L["summarize"](rank, relevance)
            check(np.isfinite(list(stats.values())).all() and hits.shape == (1000,), "invalid scores")
            rows.append(dict(arm=arm, draw=draw, **stats, score_seconds=perf_counter()-tick,
                             ranking_sha256=A["A"]["fingerprint"](rank)))
            groups[arm, draw] = hits
            counts.extend(dict(arm=arm, draw=draw, image=i, hits=int(v)) for i, v in enumerate(hits))
            A["write_rows"](out/"017a_metrics.csv", rows)
            A["write_rows"](out/"017a_groups.csv", counts)
            print(arm, draw, "scored", flush=True)
    screen = inference(groups)
    A["write_json"](out/"017a_screen.json", screen)
    timings = benchmark(torch, models, heads, paths, galleries)
    A["write_rows"](out/"017a_timings.csv", timings)
    for arm in ARMS:
        timing[arm+"_median_p95_ms"] = np.percentile(
            [r["seconds"]*1000 for r in timings if r["arm"] == arm], [50, 95]).tolist()
    timing.update(wall_seconds=perf_counter()-started, cpu_seconds=process_time()-cpu,
                  peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, features_float64_sha256=features,
                  cpu=next(s.strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in s),
                  affinity=sorted(os.sched_getaffinity(0)), threads=torch.get_num_threads(), platform=platform.platform(),
                  python=platform.python_version(), versions={p: version(p) for p in
                      ("numpy", "scipy", "torch", "torchvision", "transformers", "pillow", "tokenizers")})
    A["write_json"](out/"017a_environment.json", timing)
    print(screen, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("source-cache", "target-cache", "source-assets", "target-assets", "mobile", "large",
                 "dino", "minilm", "selection", "selection-summary", "feature-cache", "large-cache", "assets", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(parser.parse_args())
