"""EXP018A. Frozen, fixed-prefix DINOv2 with matched direct PLS-SVD."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import platform
from resource import getrusage, RUSAGE_SELF
from runpy import run_path
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = run_path(str(ROOT/"experiments/017a_independent_direct.py"))
A, C, D, W, L = (P[k] for k in ("A", "C", "D", "W", "L"))
check, read, digest, DRAWS = (P[k] for k in ("check", "read", "digest", "DRAWS"))
write, table = A["write_json"], A["write_rows"]
DEPTHS = (12, 9, 6)
BASE = "revision-withheld"


def archived(name):
    return list(csv.DictReader((ROOT/f"results/017a_{name}.csv").read_text().splitlines()))


def fingerprint(x):
    check(np.isfinite(x).all(), "nonfinite features")
    return sha256(x.tobytes()).hexdigest()


def encoder(path):
    from transformers import AutoImageProcessor, AutoModel
    processor = AutoImageProcessor.from_pretrained(path, use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval().requires_grad_(False)
    check(len(model.encoder.layer) == model.config.num_hidden_layers == 12, "expected 12 transformer blocks")
    return model, processor


def pixels(processor, paths):
    return processor(images=[W["rgb"](p) for p in paths], return_tensors="pt").pixel_values


def standalone(model, x, depth):
    check(depth in DEPTHS, "unregistered exit")
    h = model.embeddings(x)
    for i in range(depth):
        h = model.encoder.layer[i](h)[0]
    return h, model.layernorm(h)


def verify_exit(model, x, depth, reference):
    raw = reference.hidden_states[depth]
    expected = reference.last_hidden_state if depth == 12 else model.layernorm(raw)
    calls = []
    modules = list(model.encoder.layer) + [model.layernorm]
    hooks = [m.register_forward_pre_hook(lambda module, args, n=i: calls.append(n))
             for i, m in enumerate(modules, 1)]
    try:
        observed, normalized = standalone(model, x, depth)
    finally:
        for hook in hooks:
            hook.remove()
    check(calls == [*range(1, depth+1), 13], "unexpected block or final norm execution")
    errors = [(u-v).abs().max().item() for u, v in ((observed, raw), (normalized, expected))]
    check(np.isfinite(errors).all() and max(errors) <= 1e-6, "tap mismatch")
    return dict(depth=depth, executed=calls[:-1], block_count=len(calls)-1, final_norm_calls=calls.count(13),
                raw_max_abs=errors[0], normalized_max_abs=errors[1])


def usage(start, cpu):
    return dict(wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu,
                peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, affinity=sorted(os.sched_getaffinity(0)))


def train_features(directory, path):
    start, cpu = perf_counter(), process_time()
    torch = W["torch_cpu"]()
    model, processor = encoder(path)
    paths = read(directory/"train.json")
    collected = {6: [], 9: []}
    with torch.inference_mode():
        for j in range(0, len(paths), 16):
            h = model.embeddings(pixels(processor, paths[j:j+16]))
            for i in range(1, 10):
                h = model.encoder.layer[i-1](h)[0]
                if i in collected:
                    collected[i].append(model.layernorm(h)[:, 0].contiguous().numpy())
            if j % 800 == 0:
                print("Training images", j, "/", len(paths), flush=True)
    for depth, values in collected.items():
        np.save(directory/f"train{depth}.npy", np.concatenate(values), allow_pickle=False)
    write(directory/"worker.json", usage(start, cpu))


def gallery_features(model, processor, paths, out):
    values = {d: [] for d in DEPTHS}
    traces = []
    for i, path in enumerate(paths):
        x = pixels(processor, [path])
        ref = model(pixel_values=x, output_hidden_states=True)
        for d in DEPTHS:
            if i < 3:
                traces.append(dict(image=i, **verify_exit(model, x, d, ref)))
            z = ref.last_hidden_state if d == 12 else model.layernorm(ref.hidden_states[d])
            values[d].append(z[0, 0].numpy().copy())
        if i == 2:
            write(out/"018a_traces.json", traces)
            print("All standalone block sequences and outputs verified", flush=True)
        if i % 200 == 199:
            print("Gallery images", i+1, flush=True)
    return {d: np.stack(v).astype(np.float64) for d, v in values.items()}


def parity(draw, metrics, ranks, hits, pair_hash):
    def selected(name):
        return [r for r in archived(name) if r["arm"] == "DINO" and int(r["draw"]) == draw]
    ref, = selected("metrics")
    fit, = selected("fits")
    groups = selected("groups")
    check([int(r["image"]) for r in groups] == list(range(1000)), "historical order")
    errors = {k: abs(v-float(ref[k])) for k, v in metrics.items()}
    result = dict(draw=draw, errors=errors, training_match=pair_hash == fit["paired_input_sha256"],
                  rank_match=ranks == ref["ranking_sha256"],
                  count_matches=int(np.sum(hits == [int(r["hits"]) for r in groups])))
    check(result["training_match"] and result["rank_match"] and result["count_matches"] == 1000
          and max(errors.values()) <= 1e-12, "full depth parity failed")
    return result


def evaluate(out, train, text, subsets, query, galleries):
    references, rows, counts = [], [], []
    groups, heads, normalized = {}, {}, {}
    relevance = np.repeat(np.eye(1000, dtype=bool), 5, axis=0)
    for depth in DEPTHS:
        for draw, ids in subsets.items():
            x, y = text[ids], train[depth][ids]
            check(x.shape == y.shape == (3200, 384), "fit shape")
            pair_hash = sha256(x.tobytes()+y.tobytes()).hexdigest()
            tick = perf_counter()
            head = heads[depth, draw] = A["m4"](x, y)
            fit_time = perf_counter()-tick
            tick = perf_counter()
            q, g = head.project(query, galleries[depth])
            normalized[depth, draw] = A["unit"](g)
            order = A["rank"](q, g)
            metrics, hits = L["summarize"](order, relevance)
            score_time = perf_counter()-tick
            check(np.isfinite(list(metrics.values())).all() and hits.shape == (1000,), "scores")
            ranks = A["A"]["fingerprint"](order)
            if depth == 12:
                references.append(parity(draw, metrics, ranks, hits, pair_hash))
            groups[depth, draw] = hits
            rows.append(dict(depth=depth, draw=draw, **metrics, ranking_sha256=ranks,
                             paired_input_sha256=pair_hash, fit_seconds=fit_time, score_seconds=score_time,
                             image_head_bytes=head.y_mean.nbytes+head.y_projection.nbytes,
                             text_head_bytes=head.x_mean.nbytes+head.x_projection.nbytes))
            counts.extend(dict(depth=depth, draw=draw, image=i, hits=int(h)) for i, h in enumerate(hits))
        if depth == 12:
            write(out/"018a_parity.json", references)
            print("Full depth verified against all 3000 EXP017A counts and three rankings", flush=True)
        table(out/"018a_metrics.csv", rows)
        table(out/"018a_groups.csv", counts)
    return groups, heads, normalized


def benchmark(model, processor, paths, heads, normalized):
    check(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()), "residual hooks")
    schedule = [(i, d, p, dict(Small=6, Large=9, DINO=12)[a]) for i, d, p, a in P["schedule"]()]
    check([(i, d, p) for i, d, p, _ in schedule] ==
          [(int(r["image"]), int(r["draw"]), int(r["position"])) for r in archived("timings")], "timing order")

    def ingest(image, draw, depth):
        head = heads[depth, draw]
        tick = perf_counter()
        _, z = standalone(model, pixels(processor, [paths[image]]), depth)
        vector = z[0, 0].numpy().astype(np.float64)
        projected = W["unit1"]((vector-head.y_mean) @ head.y_projection)
        seconds = perf_counter()-tick
        error = float(np.max(np.abs(projected-normalized[depth, draw][image])))
        check(error <= 1e-6 and 0 < seconds < np.inf, "invalid timed projection")
        return seconds, error

    for i, draw in enumerate(DRAWS):
        for depth in DEPTHS:
            ingest(i, draw, depth)
    rows = []
    for image, draw, position, depth in schedule:
        seconds, error = ingest(image, draw, depth)
        rows.append(dict(image=image, draw=draw, position=position, depth=depth,
                         seconds=seconds, projection_max_abs=error))
    return rows


def decisions(lo, hi, ratio):
    check(np.isfinite([lo, hi, ratio]).all() and lo <= hi and ratio > 0, "invalid decision data")
    quality = "PASS" if lo > -1 else "FAIL" if hi < -1 else "INCONCLUSIVE"
    cost = "PASS" if ratio >= 1.2 else "FAIL"
    overall = "FAIL" if "FAIL" in (quality, cost) else quality
    return dict(quality=quality, cost=cost, overall=overall)


def inference(groups, timings):
    idx = np.random.Generator(np.random.PCG64(61801)).integers(0, 1000, (10000, 1000))
    contrasts, latency = {}, {}
    for depth in DEPTHS:
        seconds = [r["seconds"] for r in timings if r["depth"] == depth]
        check(len(seconds) == 180, "incomplete benchmark")
        latency[depth] = np.percentile(seconds, [50, 95]).tolist()
        if depth != 12:
            delta = np.stack([groups[depth, d]-groups[12, d] for d in DRAWS])
            totals = delta.sum(0)
            bootstrap = totals[idx].sum(1)/150
            contrasts[depth] = dict(pp=totals.sum()/150, per_draw_pp=(delta.sum(1)/50).tolist(),
                                    ci95_pp=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                                    speedup=latency[12][0]/latency[depth][0])
    return dict(versus_12=contrasts, p50_p95_seconds=latency,
                **decisions(*contrasts[9]["ci95_pp"], contrasts[9]["speedup"]))


def run(args):
    start, cpu = perf_counter(), process_time()
    out, private = args.output, args.private
    out.mkdir()
    private.mkdir(mode=0o700)
    check(os.sched_getaffinity(0) == {0}, "pin main to core zero")
    check(not L["git"]("status", "--porcelain", "--untracked-files=no"), "tracked changes")
    for line in L["git"]("show", BASE+":manifests/017a_SHA256SUMS").decode().splitlines():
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
    write(private/"train.json", training)
    text = C["prefix_features"](source[0][ids], arrays["minilm"], union)
    train = {12: C["prefix_features"](source[1][ids], arrays["dinov2"], union)}
    env = dict(base=BASE, implementation=L["git"]("rev-parse", "HEAD").decode().strip(),
               verify_seconds=perf_counter()-start, python=platform.python_version(), system=platform.platform(),
               cpu=next(x for x in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in x),
               versions={k: version(k) for k in ("torch", "transformers", "numpy", "scipy", "pillow", "tokenizers")})
    evidence.update(additions=metadata, gallery=digest(ROOT/"manifests/017a_index.json"),
                    mapping=digest(args.assets/"private.json"), unique_training=len(training),
                    train_text=fingerprint(text), fixed_draws={d: A["A"]["fingerprint"](s) for d, s in subsets.items()})
    write(out/"018a_inputs.json", evidence)
    print("Inputs verified", flush=True)
    command = ["taskset", "-c", "1", sys.executable, str(ROOT/"scripts/006a_offline.py"),
               __file__, "worker", str(private), str(args.dino)]
    with subprocess.Popen(command) as worker:
        try:
            torch = W["torch_cpu"]()
            tick = perf_counter()
            model, processor = encoder(args.dino)
            env.update(model_load_seconds=perf_counter()-tick, threads=torch.get_num_threads(),
                       loaded_parameter_bytes=sum(v.numel()*v.element_size() for v in model.parameters()),
                       loaded_buffer_bytes=sum(v.numel()*v.element_size() for v in model.buffers()))
            with torch.inference_mode():
                tick = perf_counter()
                gallery = gallery_features(model, processor, paths, out)
                env["gallery_and_trace_seconds"] = perf_counter()-tick
            query, env["MiniLM"] = C["encode_text"](args, range(len(captions)), [{"caption0": t} for t in captions], torch)
            query = query.astype(np.float64)
            expected = read(ROOT/"results/017a_environment.json")["features_float64_sha256"]
            check(fingerprint(query) == expected["text"] and fingerprint(gallery[12]) == expected["DINO"],
                  "EXP017A feature parity")
            check(worker.wait() == 0, "training extraction failed")
        finally:
            if worker.poll() is None:
                worker.terminate()
    env["training_worker"] = read(private/"worker.json")
    for d in (9, 6):
        train[d] = np.load(private/f"train{d}.npy", allow_pickle=False).astype(np.float64)
    evidence.update(query=fingerprint(query), gallery_features={d: fingerprint(gallery[d]) for d in DEPTHS},
                    train_features={d: fingerprint(train[d]) for d in DEPTHS})
    write(out/"018a_inputs.json", evidence)
    groups, heads, normalized = evaluate(out, train, text, subsets, query, gallery)
    env["offline_before_benchmark_seconds"] = perf_counter()-start
    tick = perf_counter()
    with torch.inference_mode():
        timings = benchmark(model, processor, paths, heads, normalized)
    env["benchmark_including_warmup_seconds"] = perf_counter()-tick
    table(out/"018a_timings.csv", timings)
    result = inference(groups, timings)
    write(out/"018a_screen.json", result)
    env.update(usage(start, cpu))
    write(out/"018a_environment.json", env)
    print("Completed", result["overall"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        train_features(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        parser = ArgumentParser()
        for name in ("source-cache", "target-cache", "source-assets", "target-assets", "mobile", "dino",
                     "minilm", "selection", "selection-summary", "feature-cache", "assets", "private", "output"):
            parser.add_argument("--"+name, type=Path, required=True)
        run(parser.parse_args())
