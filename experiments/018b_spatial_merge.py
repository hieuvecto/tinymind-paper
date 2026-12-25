"""EXP018B: dense spatial token pooling after block three."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import platform
from runpy import run_path
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = run_path(str(ROOT/"experiments/018a_fixed_depth.py"))
P, A, C, D, W, L = (OLD[k] for k in ("P", "A", "C", "D", "W", "L"))
check, read, digest, DRAWS = (OLD[k] for k in ("check", "read", "digest", "DRAWS"))
fingerprint, pixels, encoder, usage = (OLD[k] for k in ("fingerprint", "pixels", "encoder", "usage"))
write, table, decisions = OLD["write"], OLD["table"], OLD["decisions"]
BASE = "revision-withheld"
RATES = (100, 75, 50)


def archived(name):
    return list(csv.DictReader((ROOT/f"results/018a_{name}.csv").read_text().splitlines()))


def groups(height, width, rate):
    check(height > 0 and width > 0 and not (height % 2 or width % 2) and rate in RATES, "invalid grid")
    result = []
    for row in range(height):
        for col in range(0, width, 2):
            first = row*width + col
            if rate == 50 or (rate == 75 and row % 2 == (row//2 + col//2) % 2):
                result.append((first, first+1))
            else:
                result.extend([(first,), (first+1,)])
    check([p for g in result for p in g] == list(range(height*width)), "patch coverage")
    return result


def plan(torch, rate, height=16, width=16):
    if rate == 100:
        return ()
    mapping = groups(height, width, rate)
    # Include the leading CLS in the first gather, never in the averages.
    starts = [0]+[g[0]+1 for g in mapping]
    destinations = [i+1 for i, g in enumerate(mapping) if len(g) == 2]
    right = [g[1]+1 for g in mapping if len(g) == 2]
    return tuple(torch.tensor(a, dtype=torch.long) for a in (starts, destinations, right))


def merge(h, indices):
    if not indices:
        return h
    starts, dest, right = indices
    out = h.index_select(1, starts)
    means = (out.index_select(1, dest)+h.index_select(1, right))*0.5
    return out.index_copy_(1, dest, means)


def prefix(model, x):
    h = model.embeddings(x)
    for i in range(3):
        h = model.encoder.layer[i](h)[0]
    return h


def suffix(model, h, indices):
    h = merge(h, indices)
    for i in range(3, 12):
        h = model.encoder.layer[i](h)[0]
    return model.layernorm(h)[:, 0]


def standalone(model, x, indices):
    return suffix(model, prefix(model, x), indices)


def geometry(torch, model, x):
    emb = model.embeddings
    conv = emb.patch_embeddings.projection
    check(x.shape == (1, 3, 224, 224) and conv.kernel_size == conv.stride == (14, 14)
          and conv.padding == (0, 0), "preprocessing or patch size")
    grid = conv(x)
    check(grid.shape == (1, 384, 16, 16), "projected grid")
    raster = torch.stack([grid[:, :, i, j] for i in range(16) for j in range(16)], dim=1)
    check(torch.equal(raster, emb.patch_embeddings(x)), "raster order")
    tokens = torch.cat((emb.cls_token, raster), dim=1)
    actual = emb(x)
    check(tokens.shape == (1, 257, 384) and torch.equal(actual, tokens+emb.interpolate_pos_encoding(
        tokens, 224, 224)), "leading CLS or positions")
    return dict(input=list(x.shape), patch=list(conv.kernel_size), grid=list(grid.shape),
                raster=list(raster.shape), embedded=list(actual.shape), leading_cls=1, row_major=True)


def trace(torch, model, x, rate, indices):
    calls, outputs, handles = [], [], []
    captured = {}

    def observe(n, args, result):
        h = args[0]
        z = result[0] if n <= 12 else result
        calls.append([n, *h.shape])
        outputs.append(list(z.shape))
        if n == 3:
            captured[3] = z.clone()
        if n == 4:
            captured[4] = h.clone()

    for i, mod in enumerate([*model.encoder.layer, model.layernorm], 1):
        handles.append(mod.register_forward_hook(lambda m, a, r, n=i: observe(n, a, r)))
    try:
        vector = standalone(model, x, indices)
    finally:
        for handle in handles:
            handle.remove()
    expected = [[i, 1, 257 if i <= 3 else 1+256*rate//100, 384] for i in range(1, 14)]
    check(calls == expected and outputs == [r[1:] for r in expected], "block or final norm trace")
    h = captured[3]
    direct = [h[:, 0]]
    for group in groups(16, 16, rate):
        direct.append(h[:, [1+p for p in group]].mean(1))
    check(torch.equal(captured[4], torch.stack(direct, dim=1)), "block 4 input")
    baseline_error = None
    if rate == 100:
        baseline_error = (model(x).last_hidden_state[:, 0]-vector).abs().max().item()
        check(baseline_error <= 1e-6, "native CLS parity")
    return dict(rate=rate, block_inputs=calls[:12], block_outputs=outputs[:12], final_norm_input=calls[-1][1:],
                final_norm_calls=1, exact_merge=True, cls_preserved=True, native_max_abs=baseline_error)


def probes(torch, model, processor, plans, training, gallery, out):
    x = pixels(processor, gallery[:1])
    info = geometry(torch, model, x)
    traces, comparisons = [], []
    for i in range(3):
        x = pixels(processor, gallery[i:i+1])
        for rate in RATES:
            traces.append(dict(image=i, **trace(torch, model, x, rate, plans[rate])))
    for split, paths in (("train", training), ("gallery", gallery)):
        batch = pixels(processor, paths[:8])
        h = prefix(model, batch)
        for rate in RATES:
            batched = suffix(model, h, plans[rate]).double()
            single = torch.cat([standalone(model, pixels(processor, [p]), plans[rate]) for p in paths[:8]]).double()
            error = (single-batched).abs().amax(dim=1).tolist()
            cosine = torch.nn.functional.cosine_similarity(single, batched).tolist()
            comparisons.append(dict(split=split, rate=rate, max_abs=error, cosine=cosine))
            write(out/"018b_traces.json", dict(geometry=info, traces=traces, comparisons=comparisons))
            check(all(e <= .001 and c >= .99999 for e, c in zip(error, cosine, strict=True)), "batch parity")
    print("Geometry, block traces, merge values and batch probes passed", flush=True)


def extract(torch, model, processor, plans, directory, core):
    stats = {}
    for split, batch, cut, rates in (("train", 8, 2536, (75, 50)), ("gallery", 1, 500, RATES)):
        paths = read(directory/f"{split}.json")
        paths = paths[cut:] if core else paths[:cut]
        values = {r: [] for r in rates}
        tick = perf_counter()
        with torch.inference_mode():
            for j in range(0, len(paths), batch):
                h = prefix(model, pixels(processor, paths[j:j+batch]))
                for rate in rates:
                    values[rate].append(suffix(model, h, plans[rate]).contiguous().numpy().copy())
                if j % (400 if batch == 8 else 100) == 0:
                    print("Core", core, split, j, "/", len(paths), flush=True)
        for rate in rates:
            np.save(directory/f"{split}_{rate}_{core}.npy", np.concatenate(values[rate]), allow_pickle=False)
        stats[split] = dict(seconds=perf_counter()-tick, images=len(paths))
    return stats


def worker_main(directory, path):
    start, cpu = perf_counter(), process_time()
    torch = W["torch_cpu"]()
    check(os.sched_getaffinity(0) == {1}, "worker affinity")
    model, processor = encoder(path)
    stats = extract(torch, model, processor, {r: plan(torch, r) for r in RATES}, directory, 1)
    write(directory/"worker.json", dict(extraction=stats, **usage(start, cpu)))


def load(directory, split, rate):
    return np.concatenate([np.load(directory/f"{split}_{rate}_{i}.npy", allow_pickle=False)
                           for i in (0, 1)]).astype(np.float64)


def parity(draw, metrics, ranks, hits, pair_hash):
    def selected(name):
        return [r for r in archived(name) if r["depth"] == "12" and int(r["draw"]) == draw]
    ref, = selected("metrics")
    fit = ref
    groups = selected("groups")
    check([int(r["image"]) for r in groups] == list(range(1000)), "historical order")
    errors = {k: abs(v-float(ref[k])) for k, v in metrics.items()}
    result = dict(draw=draw, errors=errors, training_match=pair_hash == fit["paired_input_sha256"],
                  rank_match=ranks == ref["ranking_sha256"],
                  count_matches=int(np.sum(hits == [int(r["hits"]) for r in groups])))
    check(result["training_match"] and result["rank_match"] and result["count_matches"] == 1000
          and max(errors.values()) <= 1e-12, "full rate parity failed")
    return result


def evaluate(out, train, text, subsets, query, galleries):
    references, rows, counts = [], [], []
    groups, heads, normalized = {}, {}, {}
    relevance = np.repeat(np.eye(1000, dtype=bool), 5, axis=0)
    for rate in RATES:
        for draw, ids in subsets.items():
            x, y = text[ids], train[rate][ids]
            check(x.shape == y.shape == (3200, 384), "fit shape")
            pair_hash = sha256(x.tobytes()+y.tobytes()).hexdigest()
            tick = perf_counter()
            head = heads[rate, draw] = A["m4"](x, y)
            fit_time = perf_counter()-tick
            tick = perf_counter()
            q, g = head.project(query, galleries[rate])
            normalized[rate, draw] = A["unit"](g)
            order = A["rank"](q, g)
            metrics, hits = L["summarize"](order, relevance)
            score_time = perf_counter()-tick
            check(np.isfinite(list(metrics.values())).all() and hits.shape == (1000,), "scores")
            ranks = A["A"]["fingerprint"](order)
            if rate == 100:
                references.append(parity(draw, metrics, ranks, hits, pair_hash))
            groups[rate, draw] = hits
            rows.append(dict(rate=rate, draw=draw, **metrics, ranking_sha256=ranks,
                             paired_input_sha256=pair_hash, fit_seconds=fit_time, score_seconds=score_time,
                             image_head_bytes=head.y_mean.nbytes+head.y_projection.nbytes,
                             text_head_bytes=head.x_mean.nbytes+head.x_projection.nbytes))
            counts.extend(dict(rate=rate, draw=draw, image=i, hits=int(h)) for i, h in enumerate(hits))
        if rate == 100:
            write(out/"018b_parity.json", references)
            print("Unmerged baseline verified against all 3000 EXP018A counts and three rankings", flush=True)
        table(out/"018b_metrics.csv", rows)
        table(out/"018b_groups.csv", counts)
    return groups, heads, normalized


def benchmark(model, processor, paths, plans, heads, normalized):
    check(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()), "residual hooks")
    schedule = [(int(r["image"]), int(r["draw"]), int(r["position"]), {6: 50, 9: 75, 12: 100}[int(r["depth"])])
                for r in archived("timings")]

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

    for i, draw in enumerate(DRAWS):
        for rate in RATES:
            ingest(i, draw, rate)
    rows = []
    for image, draw, position, rate in schedule:
        seconds, error = ingest(image, draw, rate)
        rows.append(dict(image=image, draw=draw, position=position, rate=rate,
                         seconds=seconds, projection_max_abs=error))
    return rows


def inference(groups, timings):
    idx = np.random.Generator(np.random.PCG64(61802)).integers(0, 1000, (10000, 1000))
    contrasts, latency = {}, {}
    for rate in RATES:
        seconds = [r["seconds"] for r in timings if r["rate"] == rate]
        check(len(seconds) == 180, "incomplete benchmark")
        latency[rate] = np.percentile(seconds, [50, 95]).tolist()
        if rate != 100:
            delta = np.stack([groups[rate, d]-groups[100, d] for d in DRAWS])
            totals = delta.sum(0)
            bootstrap = totals[idx].sum(1)/150
            contrasts[rate] = dict(pp=totals.sum()/150, per_draw_pp=(delta.sum(1)/50).tolist(),
                                    ci95_pp=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                                    speedup=latency[100][0]/latency[rate][0])
    return dict(versus_100=contrasts, p50_p95_seconds=latency,
                **decisions(*contrasts[75]["ci95_pp"], contrasts[75]["speedup"]))


def run(args):
    start, cpu = perf_counter(), process_time()
    out, private = args.output, args.private
    out.mkdir()
    private.mkdir(mode=0o700)
    check(os.sched_getaffinity(0) == {0}, "pin main to core zero")
    check(not L["git"]("status", "--porcelain", "--untracked-files=no"), "tracked changes")
    archives = [L["git"]("show", BASE+f":manifests/{n}_SHA256SUMS").decode() for n in ("017a", "018a")]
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
    write(private/"train.json", training)
    text = C["prefix_features"](source[0][ids], arrays["minilm"], union)
    train = {100: C["prefix_features"](source[1][ids], arrays["dinov2"], union)}
    env = dict(base=BASE, implementation=L["git"]("rev-parse", "HEAD").decode().strip(),
               verify_seconds=perf_counter()-start, python=platform.python_version(), system=platform.platform(),
               cpu=next(x for x in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in x),
               versions={k: version(k) for k in ("torch", "transformers", "numpy", "scipy", "pillow", "tokenizers")})
    evidence.update(additions=metadata, gallery=digest(ROOT/"manifests/017a_index.json"),
                    mapping=digest(args.assets/"private.json"), unique_training=len(training),
                    train_text=fingerprint(text), fixed_draws={str(d): A["A"]["fingerprint"](s) for d, s in subsets.items()})
    history = read(ROOT/"results/018a_inputs.json")
    for field in ("train_text", "fixed_draws", "gallery", "mapping", "unique_training"):
        check(evidence[field] == history[field], field)
    check(fingerprint(train[100]) == history["train_features"]["12"], "baseline training CLS")
    write(private/"gallery.json", [str(p) for p in paths])
    write(out/"018b_inputs.json", evidence)
    print("Verified private assets, training draws, model and input hashes", flush=True)
    torch = W["torch_cpu"]()
    tick = perf_counter()
    model, processor = encoder(args.dino)
    plans = {r: plan(torch, r) for r in RATES}
    env.update(model_load_seconds=perf_counter()-tick, threads=torch.get_num_threads(),
               loaded_parameter_bytes=sum(v.numel()*v.element_size() for v in model.parameters()),
               loaded_buffer_bytes=sum(v.numel()*v.element_size() for v in model.buffers()),
               index_bytes={r: sum(v.numel()*v.element_size() for v in plans[r]) for r in RATES})
    tick = perf_counter()
    with torch.inference_mode():
        probes(torch, model, processor, plans, training, paths, out)
    env["probe_seconds"] = perf_counter()-tick
    command = ["taskset", "-c", "1", sys.executable, str(ROOT/"scripts/006a_offline.py"),
               __file__, "worker", str(private), str(args.dino)]
    with subprocess.Popen(command) as worker:
        try:
            env["extraction"] = extract(torch, model, processor, plans, private, 0)
            check(worker.wait() == 0, "worker failed")
        finally:
            if worker.poll() is None:
                worker.terminate()
    env["worker"] = read(private/"worker.json")
    query, env["MiniLM"] = C["encode_text"](args, range(len(captions)), [{"caption0": t} for t in captions], torch)
    query = query.astype(np.float64)
    train.update({r: load(private, "train", r) for r in (75, 50)})
    gallery = {r: load(private, "gallery", r) for r in RATES}
    check(fingerprint(query) == history["query"] and fingerprint(gallery[100]) == history["gallery_features"]["12"],
          "baseline gallery parity")
    evidence.update(query=fingerprint(query), gallery_features={r: fingerprint(gallery[r]) for r in RATES},
                    train_features={r: fingerprint(train[r]) for r in RATES})
    write(out/"018b_inputs.json", evidence)
    groups, heads, normalized = evaluate(out, train, text, subsets, query, gallery)
    env["offline_before_benchmark_seconds"] = perf_counter()-start
    tick = perf_counter()
    with torch.inference_mode():
        timings = benchmark(model, processor, paths, plans, heads, normalized)
    env["benchmark_including_warmup_seconds"] = perf_counter()-tick
    table(out/"018b_timings.csv", timings)
    result = inference(groups, timings)
    write(out/"018b_screen.json", result)
    env.update(usage(start, cpu))
    write(out/"018b_environment.json", env)
    print("Completed", result["overall"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker_main(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        parser = ArgumentParser()
        for name in ("source-cache", "target-cache", "source-assets", "target-assets", "mobile", "dino",
                     "minilm", "selection", "selection-summary", "feature-cache", "assets", "private", "output"):
            parser.add_argument("--"+name, type=Path, required=True)
        run(parser.parse_args())
