"""EXP012A offline source-only local corrections to existing M4 PLS-SVD."""
from argparse import ArgumentParser
from dataclasses import dataclass
import csv
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import platform
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
import subprocess
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BASE = "revision-withheld"
PROTOCOL = "revision-withheld"
OLD = run_path(str(ROOT / "experiments/013a_collective_alignment.py"))
A, H = OLD["A"], OLD["H"]
SEEDS = A["SEEDS"]
DIM, K, REPEATS = 32, 16, 10
TOL, NORM = 1e-12, 1e-12
NAMES = ("minilm_text", "dinov2_image")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def pinned(name):
    data = git("show", f"{BASE}:{name}")
    if (ROOT / name).read_bytes() != data:
        raise ValueError(f"Pinned historical file differs: {name}")
    return data


def cache(domain, directory, evidence):
    source = domain == "006a"
    table = dict((name, digest) for digest, name in
                 (line.split("  ", 1) for line in pinned(f"manifests/{domain}_SHA256SUMS").decode().splitlines()))
    index_name, meta_name = f"{domain}_index.json", f"{domain}_cache_manifest.json"
    for name in (index_name, meta_name, *(f"{key}.npy" for key in NAMES)):
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Required {domain} cache artifact missing: {path}")
        expected = table[f"cache/{domain}/{name}"]
        if H["file_hash"](path) != expected:
            raise ValueError(f"Cache fingerprint mismatch: {domain}/{name}")
        evidence[f"{domain}/{name}"] = dict(sha256=expected, bytes=path.stat().st_size)
    index, meta = (H["read_json"](directory / name) for name in (index_name, meta_name))
    idx = evidence[f"{domain}/{index_name}"]["sha256"]
    ds_name = "006a_dataset_manifest.json" if source else "008a_dataset.json"
    dataset_path = f"manifests/{ds_name}"
    dataset_sha = sha256(pinned(dataset_path)).hexdigest()
    models_path = "manifests/006a_model_manifest.json"
    models_sha = sha256(pinned(models_path)).hexdigest()
    ds = H["read_json"](ROOT / dataset_path)
    idx_field = "image_and_caption_index_sha256" if source else "index_sha256"
    model_field = "model_manifest_sha256" if source else "historical_model_manifest_sha256"
    if (meta["index_sha256"] != idx or ds[idx_field] != idx or meta["dataset_manifest_sha256"] != dataset_sha
            or meta[model_field] != models_sha):
        raise ValueError(f"Cache dataset/index/model provenance mismatch: {domain}")
    evidence[dataset_path] = dict(sha256=dataset_sha)
    evidence[models_path] = dict(sha256=models_sha)
    split = H["SPLITS"] if source else ("train",)*256+("val",)*200
    identity = "source_id_sha256" if source else "coco_image_id"
    if tuple(row["split"] for row in index) != split or any(len(row["caption_classes"]) != 5 for row in index):
        raise ValueError(f"Unexpected split order or caption groups: {domain}")
    for field in (identity, "decoded_rgb_sha256"):
        if len({r[field] for r in index}) != len(index):
            raise ValueError(f"Repeated archived {field}")
    if not source:
        for block in (index[:256], index[256:]):
            rows = [r["coco_image_id"] for r in block]
            if rows != sorted(rows) or any(r["caption_ids"] != sorted(r["caption_ids"]) for r in block):
                raise ValueError("Unexpected official COCO order")
        if len({c for r in index for c in r["caption_ids"]}) != 5*len(index):
            raise ValueError("Repeated archived COCO caption IDs")
    classes = {}
    if any(classes.setdefault(c,r["split"]) != r["split"] for r in index for c in r["caption_classes"]):
        raise ValueError("Caption equivalence crosses split")
    vectors = []
    for key in NAMES:
        file = directory / f"{key}.npy"
        spec = meta["arrays"][key]
        data = np.load(file, mmap_mode="r", allow_pickle=False)
        is_text = key == "minilm_text"
        shape = (len(index)*(5 if is_text else 1),384)
        if (data.shape != shape or list(shape) != spec["shape"] or data.dtype != np.float32
                or spec["sha256"] != evidence[f"{domain}/{file.name}"]["sha256"]
                or spec["index_sha256"] != idx or spec["bytes"] != file.stat().st_size
                or spec["path"] != file.name):
            raise ValueError(f"Cache metadata mismatch: {file.name}")
        data = (data[:4000:5] if is_text else data[:800]) if source else (data[1280:] if is_text else data[256:])
        if not np.isfinite(data).all() or np.any(np.linalg.norm(data,axis=1) <= NORM):
            raise ValueError(f"Invalid original vector: {file.name}")
        vectors.append(data.astype(np.float64))
    positives = None if source else H["relevance"](np.array([r["caption_classes"] for r in index[256:]]))
    return tuple(vectors), positives


def unit(values):
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= NORM):
        raise ValueError("Invalid projection norm at or below registered floor")
    return values / norms[:, None], float(norms.min())


@dataclass
class LocalIndex:
    ids: np.ndarray
    keys: np.ndarray
    residuals: np.ndarray

    @classmethod
    def from_pairs(cls, ids, source_text_scores, source_image_scores):
        if len(np.unique(ids)) != len(ids) or len(ids) < K:
            raise ValueError("Index must have unique original source IDs and enough pairs")
        order = np.argsort(ids)
        x, _ = unit(source_text_scores[order])
        y, _ = unit(source_image_scores[order])
        return cls(ids[order].astype(np.int64), x, y - x)

    def neighbors(self, query):
        similarity = np.einsum("qd,kd->qk", query, self.keys, optimize=False)
        return np.argsort(-similarity, axis=1, kind="stable")[:, :K]

    def bytes(self):
        return self.ids.nbytes + self.keys.nbytes + self.residuals.nbytes


def derangement(seed, size, rep):
    effective = SEEDS[0] if size == 800 else seed
    perm = A["shuffled_indices"](np.random.default_rng([121021, effective, size, rep]), size)
    if not np.array_equal(np.sort(perm), np.arange(size)) or np.any(perm == np.arange(size)):
        raise ValueError("Residual permutation violates zero-fixed-point bijection")
    return perm


def scorer(model, gallery, *, index=None, residuals=None, global_mean=None):
    def score(raw):
        q, q_norm = unit((raw - model.x_mean) @ model.x_projection)
        neighbors = None
        norm = q_norm
        if index is not None:
            neighbors = index.neighbors(q)
            q, norm = unit(q + residuals[neighbors].mean(1))
        elif global_mean is not None:
            q, norm = unit(q + global_mean)
        scores = q @ gallery.T
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite cosine score")
        return scores, H["rank_scores"](scores), neighbors, q_norm, norm
    return score


def benchmark(predict, queries):
    result = predict(queries)
    timings = []
    for _ in range(3):
        start = perf_counter()
        predict(queries)
        timings.append(perf_counter()-start)
    return result, timings


def summarize(ranking, positives):
    values, first = H["query_metrics"](ranking, positives)
    return dict(zip(A["METRICS"], (*map(float,values.mean(0)),float(np.median(first))), strict=True)), (
        values[:,0].reshape(-1,5).sum(1).astype(int))


def batch_check(predict, queries, full):
    scores, ranks, neighbors, _, _ = full
    maximum, misses, neighbor_misses = 0., 0, 0
    for i,row in enumerate(queries):
        a,b,c,_,_ = predict(row[None,:])
        maximum = max(maximum, float(np.max(np.abs(scores[i]-a[0]))))
        misses += int(not np.array_equal(ranks[i], b[0]))
        if neighbors is not None:
            neighbor_misses += int(not np.array_equal(neighbors[i], c[0]))
    if maximum > TOL or misses or neighbor_misses:
        raise ValueError("A query's output changed under batching")
    return dict(maximum_score_error=maximum, ranking_mismatches=misses, neighbor_mismatches=neighbor_misses)


def inference(groups):
    rng = np.random.default_rng(121031)
    draws = rng.integers(200,size=(10000,200))
    def compare(method):
        diff = np.stack([groups["local",s]-groups[method,s] for s in SEEDS])
        effects = diff.sum(axis=0)/15
        return dict(delta=float(diff.sum()/3000), ci95=list(map(float,np.percentile(effects[draws].mean(1),[2.5,97.5]))),
                    per_seed={str(s):float(diff[i].sum()/1000) for i,s in enumerate(SEEDS)})
    direct, global_, shuffled = (compare(m) for m in ("M4","global","deranged_mean"))
    status = A["decision"](direct["delta"],*direct["ci95"])
    return dict(status=status, primary=direct, local_minus_global=global_, local_minus_deranged=shuffled,
                locality_attribution=status=="PASS" and global_["ci95"][0]>0 and shuffled["ci95"][0]>0,
                means={m:float(sum(groups[m,s].sum() for s in SEEDS)/3000)
                       for m in ("M4","disabled","local","global","deranged_mean")},
                bootstrap_draws=10000, bootstrap_seed=121031, gallery_images=200, captions_per_image=5,
                conditioning="fixed reused gallery and fixed fits")


def run(args):
    args.output.mkdir(parents=True)
    o = args.output
    started = perf_counter()
    evidence, checks, grouped, full_order = {}, [], {}, {}
    rows = A["Log"](o/"012a_metrics.csv")
    raw_groups = A["Log"](o/"012a_groups.csv")
    parity = A["Log"](o/"012a_parity.csv")
    timings = {}
    try:
        with threadpool_limits(1):
            tick = perf_counter()
            source, _ = cache("006a",args.source_cache,evidence)
            target, positives = cache("008a",args.target_cache,evidence)
            raw = pinned("results/015a_metrics.csv")
            evidence["results/015a_metrics.csv"] = {"sha256":sha256(raw).hexdigest()}
            ref = {(int(r["pairs"]),int(r["seed"])):r for r in csv.DictReader(raw.decode().splitlines())
                   if r["method"]=="M4" and r["dimension"]=="32" and int(r["pairs"]) in (256,800)}
            timings["verification_seconds"] = perf_counter()-tick
            fits = {}
            maximum = 0.
            for n in (256,800):
                for seed in SEEDS:
                    ids = A["training_order"](seed,n)
                    a,b = (v[ids] for v in source)
                    tick = perf_counter()
                    model,_ = A["fit"]("M4",A["view"](a),A["view"](b),a,b,seed,n,DIM,3,None)
                    fit_seconds = perf_counter()-tick
                    _, gy = model.project(*target)
                    gallery,_ = unit(gy)
                    q,y = model.project(*target)
                    original = OLD["stable_scores"](q,y)
                    stats,_ = summarize(H["rank_scores"](original),positives)
                    for key,value in stats.items():
                        old = float(ref[n,seed][key])
                        error = abs(value-old)
                        maximum = max(maximum,error)
                        parity.add(dict(pairs=n,seed=seed,metric=key,archived=old,observed=value,absolute_error=error))
                    fits[n,seed] = (ids,a,b,model,gallery,original,fit_seconds)
            if maximum > TOL or len(ref)!=6:
                raise ValueError(f"Historical M4 parity failed: {maximum}")
            print(f"Exact historical parity check: 36 values, max error {maximum:.3g}",flush=True)
            for n in (256,800):
                for seed in SEEDS:
                    ids,a,b,model,gallery,original,fit_seconds = fits[n,seed]
                    tick = perf_counter()
                    index = LocalIndex.from_pairs(ids,*model.project(a,b))
                    average = index.residuals.mean(0)
                    index_seconds = perf_counter()-tick
                    base_bytes = model.storage()["fitted_bytes"]+gallery.nbytes
                    trial_rows = []
                    trial_groups = []

                    def record(method, rep, summary, counts, deployed, durations, mins, extra_fit):
                        rows.add(dict(method=method,derangement=rep,pairs=n,dimension=DIM,seed=seed,
                                      target_fit_pairs=0,role="primary" if n==256 else "secondary representative"
                                      if seed==SEEDS[0] else "secondary order check",**summary,
                                      m4_fit_seconds=fit_seconds,correction_setup_seconds=extra_fit,
                                      warm_median_seconds=float(np.median(durations)),
                                      warm_1_seconds=durations[0],warm_2_seconds=durations[1],warm_3_seconds=durations[2],
                                      min_query_norm=mins[0],min_corrected_norm=mins[1],deployed_bytes=deployed,
                                      cumulative_peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss))
                        if n==256 and method!="deranged":
                            grouped[method,seed]=counts
                        for i,count in enumerate(counts):
                            raw_groups.add(dict(method=method,derangement=rep,pairs=n,seed=seed,image_ordinal=i,hits_at_1=float(count)))

                    for method,rep in (("M4",-1),("disabled",-1),("local",-1),("global",-1),
                                       *(("deranged",i) for i in range(REPEATS))):
                        prep = 0.0
                        fp = None
                        kw = {}
                        deployed = base_bytes
                        if method in ("local","deranged"):
                            residuals = index.residuals
                            prep = index_seconds
                            if method == "deranged":
                                tick = perf_counter()
                                perm = derangement(seed,n,rep)
                                residuals = residuals[perm]
                                fp = A["fingerprint"](index.ids[perm])
                                prep += perf_counter()-tick
                            kw = {"index":index,"residuals":residuals}
                            deployed += index.bytes()
                        elif method == "global":
                            kw = {"global_mean":average}
                            deployed += average.nbytes
                            prep = index_seconds
                        predict = scorer(model,gallery,**kw)
                        out,durations = benchmark(predict,target[0])
                        scores,ranking,neighbors,*mins = out
                        if method in ("M4","disabled") and not np.array_equal(ranking,H["rank_scores"](original)):
                            raise ValueError("Disabled correction failed exact M4 rank parity")
                        if method == "local":
                            local_neighbors = neighbors
                        if method == "deranged" and not np.array_equal(neighbors,local_neighbors):
                            raise ValueError("Deranged residual control changed keys or neighbors")
                        control = batch_check(predict,target[0],out)
                        order_control = None
                        if n==800:
                            if seed==SEEDS[0]:
                                full_order[method,rep] = scores
                            else:
                                order_control = OLD["score_agreement"](full_order[method,rep],scores)
                                if not order_control["passed"]:
                                    raise ValueError("Full-source order control failed")
                        checks.append(dict(method=method,derangement=rep,pairs=n,seed=seed,**control,
                                           shuffle_sha256=fp,shuffle_fixed_points=0 if fp else None,
                                           order_check=order_control))
                        summary,counts = summarize(ranking,positives)
                        record(method,rep,summary,counts,deployed,durations,mins,prep)
                        if method=="deranged":
                            trial_rows.append((summary,durations,mins,prep))
                            trial_groups.append(counts)
                    mean_row={k:float(np.mean([r[0][k] for r in trial_rows])) for k in A["METRICS"]}
                    record("deranged_mean",-1,mean_row,np.mean(trial_groups,axis=0),base_bytes+index.bytes(),
                           np.mean([r[1] for r in trial_rows],axis=0),np.min([r[2] for r in trial_rows],axis=0),
                           float(np.mean([r[3] for r in trial_rows])))
            result = inference(grouped)
            result["parity"] = dict(status="PASS",rows=36,max_absolute_error=maximum,tolerance=TOL)
            A["write_json"](o/"012a_screen.json",result)
            print(f"Primary decision: {result['status']}",flush=True)
    except Exception as error:
        A["write_json"](o/"012a_screen.json",dict(status="INVALID",reason=str(error)))
        raise
    finally:
        A["write_json"](o/"012a_inputs.json",evidence)
        A["write_json"](o/"012a_controls.json",checks)
        stats = getrusage(RUSAGE_SELF)
        A["write_json"](o/"012a_environment.json",dict(
            base=BASE,protocol=PROTOCOL,implementation=git("rev-parse","HEAD").decode().strip(),
            python=platform.python_version(),system=platform.platform(),cpu=A["cpu_description"](),
            versions={name:version(name) for name in ("numpy","scipy","threadpoolctl")},
            threadpools=threadpool_info(),wall_seconds=perf_counter()-started,
            cpu_seconds=stats.ru_utime+stats.ru_stime,peak_rss_kib=stats.ru_maxrss,**timings))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("source-cache","target-cache","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    run(parser.parse_args())
