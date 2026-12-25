"""EXP018D: fixed pooling axes under pixel and content-grid transposition."""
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
PREV = run_path(str(ROOT/"experiments/018c_adaptive_pairing.py"))
OLD, P, A, C, D, W, L = (PREV[k] for k in ("OLD", "P", "A", "C", "D", "W", "L"))
check, read, digest, DRAWS = (PREV[k] for k in ("check", "read", "digest", "DRAWS"))
fingerprint, pixels, encoder, usage = (PREV[k] for k in ("fingerprint", "pixels", "encoder", "usage"))
write, table, finish = PREV["write"], PREV["table"], PREV["finish"]
BASE = "revision-withheld"
MODES = ("original", "pixel", "grid")
ARMS = ("full", "horizontal", "vertical")


def swap_grid(content):
    b, n, d = content.shape
    check(n == 256, "expected 16 by 16 patches")
    return content.reshape(b, 16, 16, d).transpose(1, 2).reshape(b, n, d)


def input_pixels(x, mode):
    check(mode in MODES and x.shape[-2:] == (224, 224), "unexpected input")
    return x.transpose(-2, -1).contiguous() if mode == "pixel" else x


def embed(torch, model, x, mode):
    emb = model.embeddings
    x = input_pixels(x, mode)
    if mode != "grid":
        return emb(x)
    content = swap_grid(emb.patch_embeddings(x))
    tokens = torch.cat((emb.cls_token.expand(len(x), -1, -1), content), dim=1)
    return emb.dropout(tokens+emb.interpolate_pos_encoding(tokens, 224, 224))


def first_three(model, h):
    for i in range(3):
        h = model.encoder.layer[i](h)[0]
    return h


def pooled(h, arm, plans):
    return PREV["pool"](h, arm, plans)[0]


def slicing(torch, h, arm):
    grid = h[:, 1:].reshape(len(h), 16, 16, -1)
    if arm == "horizontal":
        grid = (grid[:, :, ::2]+grid[:, :, 1::2])/2
    elif arm == "vertical":
        grid = (grid[:, ::2]+grid[:, 1::2])/2
    return torch.cat((h[:, :1], grid.flatten(1, 2)), dim=1)


def axis_control(torch, h, arm, plans):
    # Post-block transpose is only an indexing control. Undo the rectangular output transpose.
    other, rows, cols = ("vertical", 8, 16) if arm == "horizontal" else ("horizontal", 16, 8)
    transposed = torch.cat((h[:, :1], swap_grid(h[:, 1:])), dim=1)
    z = pooled(transposed, other, plans)
    restored = z[:, 1:].reshape(len(h), rows, cols, -1).transpose(1, 2).flatten(1, 2)
    check(torch.equal(z[:, :1], h[:, :1]) and torch.equal(restored, pooled(h, arm, plans)[:, 1:]),
          "axis exchange mismatch")


def compare(torch, x, y):
    error = (x-y).abs().max().item()
    cosine = torch.nn.functional.cosine_similarity(x.double(), y.double()).min().item()
    check(error <= .001 and cosine >= .99999, "CLS tolerance")
    return dict(max_abs=error, cosine=cosine)


def trace(torch, model, x, mode, arm, plans, perm):
    emb = model.embeddings
    # Rebuild projected tokens from the raw convolution grid in independent output coordinates.
    image = x.permute(0, 1, 3, 2).contiguous() if mode == "pixel" else x
    grid = emb.patch_embeddings.projection(image)
    flat = torch.stack([grid[:, :, c, r] if mode == "grid" else grid[:, :, r, c]
                        for r in range(16) for c in range(16)], dim=1)
    native = torch.cat((emb.cls_token, emb.patch_embeddings(x)), dim=1)
    expected = torch.cat((emb.cls_token, flat), dim=1)+emb.interpolate_pos_encoding(native, 224, 224)
    initial = embed(torch, model, x, mode)
    check(torch.equal(expected, initial), "content or position mapping")
    calls, handles = [], []

    def observe(i, args, result):
        out = result[0] if i <= 12 else result
        check(out.shape == args[0].shape, "block shape")
        calls.append([i, *args[0].shape])

    for i, module in enumerate([*model.encoder.layer, model.layernorm], 1):
        handles.append(module.register_forward_hook(lambda m, a, r, n=i: observe(n, a, r)))
    try:
        h = first_three(model, initial)
        z = pooled(h, arm, plans)
        vector = finish(model, z)
    finally:
        for handle in handles:
            handle.remove()
    length = 257 if arm == "full" else 129
    check(calls == [[i, 1, 257 if i <= 3 else length, 384] for i in range(1, 14)], "execution trace")
    check(torch.equal(z, slicing(torch, h, arm)) and torch.equal(z[:, 0], h[:, 0]), "slicing or CLS")
    evidence = dict(mode=mode, arm=arm, blocks=calls[:12], norm=calls[12], mapping=True, slicing=True, cls=True)
    if arm != "full":
        axis_control(torch, h, arm, plans)
        shuffled = torch.cat((z[:, :1], z[:, 1:].index_select(1, perm)), dim=1)
        evidence.update(axis_swap=True, permutation=compare(torch, vector, finish(model, shuffled)))
    elif mode == "original":
        err = (vector-model(x).last_hidden_state[:, 0]).abs().max().item()
        check(err <= 1e-6, "native CLS parity")
        evidence["native_error"] = err
    return vector, evidence


def probes(torch, model, processor, plans, paths, out):
    batch = pixels(processor, paths[:3])
    geometry = OLD["geometry"](torch, model, batch[:1])
    p = np.random.Generator(np.random.PCG64(61805)).permutation(128)
    perm = torch.tensor(p, dtype=torch.long)
    for arm in ARMS[1:]:
        check(plans[arm].flatten().sort().values.tolist() == list(range(256)), "coverage")
    rows = []
    for mode in MODES:
        h = first_three(model, embed(torch, model, batch, mode))
        for arm in ARMS:
            reference = finish(model, pooled(h, arm, plans))
            for i in range(3):
                v, record = trace(torch, model, pixels(processor, paths[i:i+1]), mode, arm, plans, perm)
                rows.append(dict(image=i, batch=compare(torch, v, reference[i:i+1]), **record))
    write(out/"018d_controls.json", dict(geometry=geometry, permutation=p.tolist(), coverage=256, probes=rows))
    print("Geometry, slicing, block calls, batch, transpose and permutation checks passed", flush=True)


def extract(torch, model, processor, plans, directory, mode):
    costs = {}
    with torch.inference_mode():
        for split in ("train", "gallery"):
            paths = read(directory/f"{split}.json")
            tick = perf_counter()
            arrays = {a: np.empty((len(paths), 384), dtype=np.float32) for a in ARMS}
            for j in range(0, len(paths), 16):
                x = pixels(processor, paths[j:j+16])
                h = first_three(model, embed(torch, model, x, mode))
                for arm in ARMS:
                    arrays[arm][j:j+len(x)] = finish(model, pooled(h, arm, plans)).numpy()
                if j % 400 == 0:
                    print(mode, split, j+len(x), "/", len(paths), flush=True)
            for arm, data in arrays.items():
                check(np.isfinite(data).all(), "nonfinite CLS")
                np.save(directory/f"{mode}_{split}_{arm}.npy", data, allow_pickle=False)
            costs[split] = dict(seconds=perf_counter()-tick, images=len(paths),
                                cache_bytes=sum(a.nbytes for a in arrays.values()))
    return costs


def worker_main(directory, path):
    start, cpu = perf_counter(), process_time()
    torch = W["torch_cpu"]()
    check(os.sched_getaffinity(0) == {1}, "worker affinity")
    model, processor = encoder(path)
    stats = extract(torch, model, processor, PREV["plans_for"](torch), directory, "grid")
    write(directory/"worker.json", dict(extraction=stats, **usage(start, cpu)))


def parity(arm, draw, metrics, ranks, hits, pair_hash):
    def selected(name):
        with (ROOT/f"results/018c_{name}.csv").open() as f:
            return [r for r in csv.DictReader(f) if r["arm"] == arm and int(r["draw"]) == draw]
    ref, = selected("metrics")
    groups = selected("groups")
    check([int(r["image"]) for r in groups] == list(range(1000)), "historical order")
    errors = {k: abs(v-float(ref[k])) for k, v in metrics.items()}
    result = dict(arm=arm, draw=draw, errors=errors, training_match=pair_hash == ref["paired_input_sha256"],
                  rank_match=ranks == ref["ranking_sha256"],
                  count_matches=int(np.sum(hits == [int(r["hits"]) for r in groups])))
    check(result["training_match"] and result["rank_match"] and result["count_matches"] == 1000
          and max(errors.values()) <= 1e-12, "reference parity failed")
    return result


def evaluate(out, mode, train, text, subsets, query, galleries, rows, counts):
    references = []
    relevance = np.repeat(np.eye(1000, dtype=bool), 5, axis=0)
    for arm in ARMS:
        for draw, ids in subsets.items():
            x, y = text[ids], train[arm][ids]
            check(x.shape == y.shape == (3200, 384), "fit shape")
            pair_hash = sha256(x.tobytes()+y.tobytes()).hexdigest()
            tick = perf_counter()
            head = A["m4"](x, y)
            fit_time = perf_counter()-tick
            tick = perf_counter()
            q, g = head.project(query, galleries[arm])
            order = A["rank"](q, g)
            metrics, hits = L["summarize"](order, relevance)
            score_time = perf_counter()-tick
            check(np.isfinite(list(metrics.values())).all() and hits.shape == (1000,), "scores")
            ranks = A["A"]["fingerprint"](order)
            if mode == "original":
                references.append(parity(arm, draw, metrics, ranks, hits, pair_hash))
            counts[mode, arm, draw] = hits
            rows.append(dict(mode=mode, arm=arm, draw=draw, **metrics, ranking_sha256=ranks,
                             paired_input_sha256=pair_hash, fit_seconds=fit_time, score_seconds=score_time))
    if references:
        write(out/"018d_parity.json", references)
    table(out/"018d_metrics.csv", rows)
    table(out/"018d_groups.csv", [dict(draw=d, image=i, **{m+"_"+a: int(h[i]) for (m, a, s), h in counts.items()
                                                           if s == d}) for d in DRAWS for i in range(1000)])
    print(mode, "complete", flush=True)


def decision(lo, hi):
    check(np.isfinite([lo, hi]).all() and lo <= hi, "invalid interval")
    return "PASS" if hi < 0 else "FAIL" if lo > 0 else "INCONCLUSIVE"


def inference(counts):
    indices = np.random.Generator(np.random.PCG64(61804)).integers(0, 1000, (10000, 1000))
    contrasts = {}
    for mode in MODES:
        f, h, v = (np.stack([counts[mode, a, d] for d in DRAWS]) for a in ARMS)
        contrasts["G_"+mode] = h-v
        contrasts[mode+"_horizontal_minus_full"] = h-f
        contrasts[mode+"_vertical_minus_full"] = v-f
    for a, b in (("pixel", "original"), ("grid", "original"), ("pixel", "grid")):
        contrasts["G_"+a+"_minus_"+b] = contrasts["G_"+a]-contrasts["G_"+b]
    results = {}
    for name, delta in contrasts.items():
        totals = delta.sum(0)
        bootstrap = totals[indices].sum(1)/150
        results[name] = dict(pp=totals.sum()/150, per_draw_pp=(delta.sum(1)/50).tolist(),
                             ci95_pp=np.percentile(bootstrap, [2.5, 97.5]).tolist())
    primary = decision(*results["G_pixel"]["ci95_pp"])
    return dict(primary=primary, reversal=bool(primary == "PASS" and results["G_original"]["ci95_pp"][0] > 0),
                contrasts=results)


def run(args):
    start, cpu = perf_counter(), process_time()
    out, private = args.output, args.private
    out.mkdir()
    private.mkdir(mode=0o700)
    check(os.sched_getaffinity(0) == {0}, "pin main to core zero")
    check(not L["git"]("status", "--porcelain", "--untracked-files=no"), "tracked changes")
    archives = [L["git"]("show", BASE+f":manifests/{n}_SHA256SUMS").decode() for n in ("017a", "018a", "018b", "018c")]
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
    history = read(ROOT/"results/018c_inputs.json")
    for field in ("train_text", "fixed_draws", "gallery", "mapping", "unique_training"):
        check(evidence[field] == history[field], field)
    train["horizontal"] = OLD["load"](args.baseline, "train", 50)
    train["vertical"] = OLD["load"](args.vertical, "train", "vertical")
    gallery = {"full": OLD["load"](args.baseline, "gallery", 100),
               "horizontal": OLD["load"](args.baseline, "gallery", 50),
               "vertical": OLD["load"](args.vertical, "gallery", "vertical")}
    for arm in ARMS:
        check(fingerprint(train[arm]) == history["train_features"][arm] and
              fingerprint(gallery[arm]) == history["gallery_features"][arm], "baseline cache mismatch")
    write(private/"gallery.json", [str(p) for p in paths])
    evidence.update(original_train={a: fingerprint(train[a]) for a in ARMS},
                    original_gallery={a: fingerprint(gallery[a]) for a in ARMS})
    torch = W["torch_cpu"]()
    tick = perf_counter()
    model, processor = encoder(args.dino)
    plans = PREV["plans_for"](torch)
    env.update(model_load_seconds=perf_counter()-tick, threads=torch.get_num_threads(),
               parameter_bytes=sum(v.numel()*v.element_size() for v in model.parameters()))
    tick = perf_counter()
    with torch.inference_mode():
        probes(torch, model, processor, plans, paths, out)
    env["probe_seconds"] = perf_counter()-tick
    query, env["MiniLM"] = C["encode_text"](args, range(len(captions)), [{"caption0": t} for t in captions], torch)
    query = query.astype(np.float64)
    check(fingerprint(query) == history["query"], "baseline text")
    evidence["query"] = fingerprint(query)
    write(out/"018d_inputs.json", evidence)
    rows, counts = [], {}
    evaluate(out, "original", train, text, subsets, query, gallery, rows, counts)
    print("All 9000 historical counts and nine rank fingerprints verified", flush=True)
    command = ["taskset", "-c", "1", sys.executable, str(ROOT/"scripts/006a_offline.py"),
               __file__, "worker", str(private), str(args.dino)]
    with subprocess.Popen(command) as worker:
        try:
            env["pixel"] = extract(torch, model, processor, plans, private, "pixel")
            check(worker.wait() == 0, "grid extraction failed")
        finally:
            if worker.poll() is None:
                worker.terminate()
    env["grid_worker"] = read(private/"worker.json")
    for mode in MODES[1:]:
        arrays = []
        for split in ("train", "gallery"):
            features = {a: np.load(private/f"{mode}_{split}_{a}.npy", allow_pickle=False).astype(np.float64)
                        for a in ARMS}
            evidence[mode+"_"+split] = {a: fingerprint(features[a]) for a in ARMS}
            arrays.append(features)
        evaluate(out, mode, arrays[0], text, subsets, query, arrays[1], rows, counts)
    write(out/"018d_inputs.json", evidence)
    result = inference(counts)
    write(out/"018d_screen.json", result)
    env.update(usage(start, cpu))
    write(out/"018d_environment.json", env)
    print("Completed", result["primary"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker_main(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        parser = ArgumentParser()
        for name in ("source-cache", "target-cache", "source-assets", "target-assets", "mobile", "dino",
                     "minilm", "selection", "selection-summary", "feature-cache", "assets", "baseline",
                     "vertical", "private", "output"):
            parser.add_argument("--"+name, type=Path, required=True)
        run(parser.parse_args())
