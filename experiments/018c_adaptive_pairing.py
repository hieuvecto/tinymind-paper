"""EXP018C: adaptive horizontal and vertical pairing after block three."""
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
OLD = run_path(str(ROOT/"experiments/018b_spatial_merge.py"))
P, A, C, D, W, L = (OLD[k] for k in ("P", "A", "C", "D", "W", "L"))
check, read, digest, DRAWS = (OLD[k] for k in ("check", "read", "digest", "DRAWS"))
fingerprint, pixels, encoder, usage = (OLD[k] for k in ("fingerprint", "pixels", "encoder", "usage"))
write, table, prefix = OLD["write"], OLD["table"], OLD["prefix"]
BASE = "revision-withheld"
ARMS = ("full", "horizontal", "adaptive", "vertical")
REFERENCE = {"full": "100", "horizontal": "50"}


def archived(name):
    return list(csv.DictReader((ROOT/f"results/018b_{name}.csv").read_text().splitlines()))


def plans_for(torch):
    # Raster indices exclude CLS. Tile corners are top left, top right, bottom left, bottom right.
    tiles = torch.arange(256).view(8, 2, 8, 2).permute(0, 2, 1, 3).reshape(64, 4)
    horizontal = tiles.reshape(128, 2)
    vertical = tiles[:, [0, 2, 1, 3]].reshape(128, 2)
    return dict(tiles=tiles, horizontal=horizontal[horizontal[:, 0].argsort()],
                vertical=vertical[vertical[:, 0].argsort()])


def choose(patches, tiles):
    import torch
    norms = torch.linalg.vector_norm(patches, dim=-1)
    unit = patches/norms.clamp_min(1e-8).unsqueeze(-1)
    a, b, c, d = unit[:, tiles].unbind(2)
    h = (a*b).sum(-1)+(c*d).sum(-1)
    v = (a*c).sum(-1)+(b*d).sum(-1)
    return v > h, v-h, norms


def pairs_for(mask, tiles):
    import torch
    oriented = torch.where(mask.unsqueeze(-1), tiles[:, [0, 2, 1, 3]], tiles)
    pairs = oriented.reshape(len(mask), 128, 2)
    order = pairs[:, :, 0].argsort(dim=1)
    return pairs.gather(1, order.unsqueeze(-1).expand(-1, -1, 2))


def pool(h, arm, plans):
    import torch
    if arm == "full":
        return h, None
    patches = h[:, 1:]
    if arm == "adaptive":
        stats = choose(patches, plans["tiles"])
        pairs = pairs_for(stats[0], plans["tiles"])
        selected = patches.gather(1, pairs.reshape(len(h), 256, 1).expand(-1, -1, h.size(-1)))
    else:
        stats = None
        selected = patches.index_select(1, plans[arm].flatten())
    pooled = (selected[:, ::2]+selected[:, 1::2])*0.5
    return torch.cat((h[:, :1], pooled), dim=1), stats


def finish(model, h):
    for i in range(3, 12):
        h = model.encoder.layer[i](h)[0]
    return model.layernorm(h)[:, 0]


def forward(model, x, arm, plans):
    raw = prefix(model, x)
    tick = perf_counter()
    h, stats = pool(raw, arm, plans)
    elapsed = perf_counter()-tick
    return finish(model, h), stats, elapsed


def direct(torch, h, arm):
    if arm == "full":
        return h, []
    pairs, choices = [], []
    for row in range(0, 16, 2):
        for col in range(0, 16, 2):
            a = row*16+col+1
            b, c, d = a+1, a+16, a+17
            def sim(i, j):
                return torch.nn.functional.cosine_similarity(h[:, i], h[:, j], dim=1, eps=1e-8)
            vertical = arm == "vertical" or (arm == "adaptive" and bool(sim(a, c)+sim(b, d) > sim(a, b)+sim(c, d)))
            choices.append(vertical)
            pairs.extend([(a, c), (b, d)] if vertical else [(a, b), (c, d)])
    check(sorted(i for pair in pairs for i in pair) == list(range(1, 257)), "patch coverage")
    return torch.stack([h[:, 0]]+[(h[:, i]+h[:, j])/2 for i, j in sorted(pairs)], dim=1), choices


def trace(torch, model, x, arm, plans):
    calls, outputs, captured, handles = [], [], {}, []

    def observe(i, args, result):
        calls.append([i, *args[0].shape])
        outputs.append(list((result[0] if i <= 12 else result).shape))
        if i == 3:
            captured[3] = result[0].clone()
        if i == 4:
            captured[4] = args[0].clone()

    for i, mod in enumerate([*model.encoder.layer, model.layernorm], 1):
        handles.append(mod.register_forward_hook(lambda m, a, r, n=i: observe(n, a, r)))
    try:
        z, stats, _ = forward(model, x, arm, plans)
    finally:
        for handle in handles:
            handle.remove()
    length = 257 if arm == "full" else 129
    expected = [[i, 1, 257 if i <= 3 else length, 384] for i in range(1, 14)]
    check(calls == expected and outputs == [r[1:] for r in expected], "block trace")
    target, choices = direct(torch, captured[3], arm)
    check(torch.equal(captured[4], target), "independent pairing or CLS mismatch")
    if stats is not None:
        check(choices == stats[0][0].tolist(), "adaptive choices")
    error = None
    if arm == "full":
        error = (model(x).last_hidden_state[:, 0]-z).abs().max().item()
        check(error <= 1e-6, "native CLS")
    return dict(arm=arm, block_inputs=calls[:12], block_outputs=outputs[:12], final_norm_input=calls[-1][1:],
                final_norm_calls=1, exact_merge=True, cls_preserved=True, native_max_abs=error,
                vertical_mask=choices if arm == "adaptive" else [])


def probes(torch, model, processor, plans, training, gallery, out):
    info = OLD["geometry"](torch, model, pixels(processor, gallery[:1]))
    traces = [dict(image=i, **trace(torch, model, pixels(processor, [gallery[i]]), arm, plans))
              for i in range(3) for arm in ARMS]
    comparisons = []
    for split, paths in (("train", training), ("gallery", gallery)):
        batch = pixels(processor, paths[:8])
        for arm in ARMS:
            z, stats, _ = forward(model, batch, arm, plans)
            singles = [forward(model, pixels(processor, [p]), arm, plans) for p in paths[:8]]
            if stats is not None:
                check(torch.equal(stats[0], torch.cat([s[1][0] for s in singles])), "batch choices")
            single = torch.cat([s[0] for s in singles]).double()
            error = (single-z.double()).abs().amax(dim=1).tolist()
            cosine = torch.nn.functional.cosine_similarity(single, z.double()).tolist()
            comparisons.append(dict(split=split, arm=arm, max_abs=error, cosine=cosine,
                                    matched_choices=512 if stats is not None else 0))
            write(out/"018c_traces.json", dict(geometry=info, traces=traces, comparisons=comparisons))
            check(all(e <= .001 and c >= .99999 for e, c in zip(error, cosine, strict=True)), "batch CLS")
    print("Geometry, all block traces, pairing and batch checks passed", flush=True)


def mask_hash(mask):
    return sha256(mask.numpy().tobytes()).hexdigest()


def summarize_choices(stats, split, offset):
    mask, gap, norms = stats
    check(np.isfinite(gap.numpy()).all() and np.isfinite(norms.numpy()).all(), "nonfinite scores")
    return [dict(split=split, image=offset+i, vertical=int(m.sum()), horizontal=64-int(m.sum()),
                 ties=int((g == 0).sum()), near=int((g.abs() <= 1e-6).sum()), min_abs_gap=float(g.abs().min()),
                 clamped=int((n < 1e-8).sum()), mask_sha256=mask_hash(m))
            for i, (m, g, n) in enumerate(zip(mask, gap, norms, strict=True))]


def extract(torch, model, processor, plans, directory, core):
    stats, records = {}, []
    for split, batch, cut in (("train", 8, 2536), ("gallery", 1, 500)):
        paths = read(directory/f"{split}.json")
        paths = paths[cut:] if core else paths[:cut]
        values = {"adaptive": [], "vertical": []}
        tick = perf_counter()
        with torch.inference_mode():
            for j in range(0, len(paths), batch):
                h = prefix(model, pixels(processor, paths[j:j+batch]))
                for arm in values:
                    y, selection = pool(h, arm, plans)
                    if selection is not None:
                        records.extend(summarize_choices(selection, split, core*cut+j))
                    values[arm].append(finish(model, y).contiguous().numpy().copy())
                if j % (400 if batch == 8 else 100) == 0:
                    print("Core", core, split, j, "/", len(paths), flush=True)
        for arm, items in values.items():
            np.save(directory/f"{split}_{arm}_{core}.npy", np.concatenate(items), allow_pickle=False)
        stats[split] = dict(seconds=perf_counter()-tick, images=len(paths))
    write(directory/f"choices{core}.json", records)
    return stats


def worker_main(directory, path):
    start, cpu = perf_counter(), process_time()
    torch = W["torch_cpu"]()
    check(os.sched_getaffinity(0) == {1}, "worker affinity")
    model, processor = encoder(path)
    stats = extract(torch, model, processor, plans_for(torch), directory, 1)
    write(directory/"worker.json", dict(extraction=stats, **usage(start, cpu)))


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


def evaluate(out, train, text, subsets, query, galleries):
    references, rows, counts = [], [], []
    groups, heads, normalized = {}, {}, {}
    relevance = np.repeat(np.eye(1000, dtype=bool), 5, axis=0)
    for arm in ARMS:
        for draw, ids in subsets.items():
            x, y = text[ids], train[arm][ids]
            check(x.shape == y.shape == (3200, 384), "fit shape")
            pair_hash = sha256(x.tobytes()+y.tobytes()).hexdigest()
            tick = perf_counter()
            head = heads[arm, draw] = A["m4"](x, y)
            fit_time = perf_counter()-tick
            tick = perf_counter()
            q, g = head.project(query, galleries[arm])
            normalized[arm, draw] = A["unit"](g)
            order = A["rank"](q, g)
            metrics, hits = L["summarize"](order, relevance)
            score_time = perf_counter()-tick
            check(np.isfinite(list(metrics.values())).all() and hits.shape == (1000,), "scores")
            ranks = A["A"]["fingerprint"](order)
            if arm in REFERENCE:
                references.append(parity(arm, draw, metrics, ranks, hits, pair_hash))
            groups[arm, draw] = hits
            rows.append(dict(arm=arm, draw=draw, **metrics, ranking_sha256=ranks,
                             paired_input_sha256=pair_hash, fit_seconds=fit_time, score_seconds=score_time,
                             image_head_bytes=head.y_mean.nbytes+head.y_projection.nbytes,
                             text_head_bytes=head.x_mean.nbytes+head.x_projection.nbytes))
            counts.extend(dict(arm=arm, draw=draw, image=i, hits=int(h)) for i, h in enumerate(hits))
        if arm in REFERENCE:
            write(out/"018c_parity.json", references)
            print(arm, "verified against all 3000 EXP018B counts and three rankings", flush=True)
        table(out/"018c_metrics.csv", rows)
        table(out/"018c_groups.csv", counts)
    return groups, heads, normalized


def schedule():
    images = list(dict.fromkeys(int(r["image"]) for r in archived("timings")))
    check(len(images) == 60, "timing subset")
    for i, image in enumerate(images):
        for j, draw in enumerate(DRAWS):
            for pos in range(4):
                yield image, draw, pos, ARMS[(i+j+pos) % 4]


def benchmark(model, processor, paths, plans, heads, normalized, choices):
    check(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()), "residual hooks")

    def ingest(image, draw, arm):
        head = heads[arm, draw]
        tick = perf_counter()
        z, stats, pool_seconds = forward(model, pixels(processor, [paths[image]]), arm, plans)
        vector = z[0].numpy().astype(np.float64)
        projected = W["unit1"]((vector-head.y_mean) @ head.y_projection)
        seconds = perf_counter()-tick
        if stats is not None:
            check(mask_hash(stats[0][0]) == choices[image], "timed choices")
        error = float(np.max(np.abs(projected-normalized[arm, draw][image])))
        check(error <= 1e-6 and 0 <= pool_seconds < seconds < np.inf, "timed vector")
        return seconds, pool_seconds, error

    for i, draw in enumerate(DRAWS):
        for arm in ARMS:
            ingest(i, draw, arm)
    rows = []
    for image, draw, position, arm in schedule():
        seconds, pooling, error = ingest(image, draw, arm)
        rows.append(dict(image=image, draw=draw, position=position, arm=arm,
                         seconds=seconds, pooling_seconds=pooling, projection_max_abs=error))
    return rows


def decisions(benefit, quality, speed):
    for lo, hi in (benefit, quality):
        check(np.isfinite([lo, hi, speed]).all() and lo <= hi and speed > 0, "invalid inference")
    b = "PASS" if benefit[0] > 0 else "FAIL" if benefit[1] <= 0 else "INCONCLUSIVE"
    q = "PASS" if quality[0] > -1 else "FAIL" if quality[1] < -1 else "INCONCLUSIVE"
    cost = "PASS" if speed >= 1.4 else "FAIL"
    gates = {b, q, cost}
    return dict(benefit=b, quality=q, cost=cost,
                overall="FAIL" if "FAIL" in gates else "PASS" if gates == {"PASS"} else "INCONCLUSIVE")


def inference(groups, timings):
    idx = np.random.Generator(np.random.PCG64(61803)).integers(0, 1000, (10000, 1000))
    boot = np.random.Generator(np.random.PCG64(61804)).integers(0, 60, (10000, 60))
    contrasts, latency, sampled, speeds = {}, {}, {}, {}
    for arm in ARMS:
        observations = [r for r in timings if r["arm"] == arm]
        seconds = np.array([r["seconds"] for r in observations]).reshape(60, 3)
        latency[arm] = dict(p50_p95=np.percentile(seconds, [50, 95]).tolist(),
                            pool_p50_p95=np.percentile([r["pooling_seconds"] for r in observations], [50, 95]).tolist())
        sampled[arm] = np.median(seconds[boot], axis=(1, 2))
        if arm != "full":
            speeds[arm] = dict(ratio=latency["full"]["p50_p95"][0]/latency[arm]["p50_p95"][0],
                               ci95=np.percentile(sampled["full"]/sampled[arm], [2.5, 97.5]).tolist())
        if arm != "adaptive":
            delta = np.stack([groups["adaptive", d]-groups[arm, d] for d in DRAWS])
            totals = delta.sum(0)
            contrasts[arm] = dict(pp=totals.sum()/150, per_draw_pp=(delta.sum(1)/50).tolist(),
                                  ci95_pp=np.percentile(totals[idx].sum(1)/150, [2.5, 97.5]).tolist())
    return dict(adaptive_minus=contrasts, seconds=latency, full_over=speeds,
                **decisions(contrasts["horizontal"]["ci95_pp"], contrasts["full"]["ci95_pp"],
                            speeds["adaptive"]["ratio"]))


def run(args):
    start, cpu = perf_counter(), process_time()
    out, private = args.output, args.private
    out.mkdir()
    private.mkdir(mode=0o700)
    check(os.sched_getaffinity(0) == {0}, "pin main to core zero")
    check(not L["git"]("status", "--porcelain", "--untracked-files=no"), "tracked changes")
    archives = [L["git"]("show", BASE+f":manifests/{n}_SHA256SUMS").decode() for n in ("017a", "018a", "018b")]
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
    train = {"full": C["prefix_features"](source[1][ids], arrays["dinov2"], union)}
    env = dict(base=BASE, implementation=L["git"]("rev-parse", "HEAD").decode().strip(),
               verify_seconds=perf_counter()-start, python=platform.python_version(), system=platform.platform(),
               cpu=next(x for x in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in x),
               versions={k: version(k) for k in ("torch", "transformers", "numpy", "scipy", "pillow", "tokenizers")})
    evidence.update(additions=metadata, gallery=digest(ROOT/"manifests/017a_index.json"),
                    mapping=digest(args.assets/"private.json"), unique_training=len(training),
                    train_text=fingerprint(text), fixed_draws={str(d): A["A"]["fingerprint"](s) for d, s in subsets.items()})
    history = read(ROOT/"results/018b_inputs.json")
    for field in ("train_text", "fixed_draws", "gallery", "mapping", "unique_training"):
        check(evidence[field] == history[field], field)
    train["horizontal"] = OLD["load"](args.baseline, "train", 50)
    gallery = {a: OLD["load"](args.baseline, "gallery", int(r)) for a, r in REFERENCE.items()}
    for arm, rate in REFERENCE.items():
        check(fingerprint(train[arm]) == history["train_features"][rate] and
              fingerprint(gallery[arm]) == history["gallery_features"][rate], "baseline cache mismatch")
    write(private/"gallery.json", [str(p) for p in paths])
    write(out/"018c_inputs.json", evidence)
    print("Verified private assets, training draws, model and input hashes", flush=True)
    torch = W["torch_cpu"]()
    tick = perf_counter()
    model, processor = encoder(args.dino)
    plans = plans_for(torch)
    env.update(model_load_seconds=perf_counter()-tick, threads=torch.get_num_threads(),
               loaded_parameter_bytes=sum(v.numel()*v.element_size() for v in model.parameters()),
               loaded_buffer_bytes=sum(v.numel()*v.element_size() for v in model.buffers()),
               index_bytes={k: v.numel()*v.element_size() for k, v in plans.items()})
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
    check(fingerprint(query) == history["query"], "baseline text")
    for arm in ("adaptive", "vertical"):
        train[arm] = OLD["load"](private, "train", arm)
        gallery[arm] = OLD["load"](private, "gallery", arm)
    records = [r for i in (0, 1) for r in read(private/f"choices{i}.json")]
    table(out/"018c_choices.csv", records)
    choices = {r["image"]: r["mask_sha256"] for r in records if r["split"] == "gallery"}
    check(len(records) == 6075 and len(choices) == 1000, "choice coverage")
    evidence.update(query=fingerprint(query), gallery_features={a: fingerprint(gallery[a]) for a in ARMS},
                    train_features={a: fingerprint(train[a]) for a in ARMS})
    write(out/"018c_inputs.json", evidence)
    groups, heads, normalized = evaluate(out, train, text, subsets, query, gallery)
    env["offline_before_benchmark_seconds"] = perf_counter()-start
    tick = perf_counter()
    with torch.inference_mode():
        timings = benchmark(model, processor, paths, plans, heads, normalized, choices)
    env["benchmark_including_warmup_seconds"] = perf_counter()-tick
    table(out/"018c_timings.csv", timings)
    result = inference(groups, timings)
    write(out/"018c_screen.json", result)
    env.update(usage(start, cpu))
    write(out/"018c_environment.json", env)
    print("Completed", result["overall"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker_main(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        parser = ArgumentParser()
        for name in ("source-cache", "target-cache", "source-assets", "target-assets", "mobile", "dino",
                     "minilm", "selection", "selection-summary", "feature-cache", "assets", "baseline", "private", "output"):
            parser.add_argument("--"+name, type=Path, required=True)
        run(parser.parse_args())
