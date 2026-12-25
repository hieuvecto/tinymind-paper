> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · EXP018E replay and numerical checks

## Historical · Public numerical records inside the private repository

Use a complete checkout of the PR tip, Python with assertions enabled, NumPy and Matplotlib as recorded below and in [the environment](../results/018e_environment.json). Run from the project root.

**Historical command from the private checkout**

```text
sha256sum -c manifests/018e_SHA256SUMS
sha256sum -c manifests/018e_FROZEN_SHA256SUMS
python scripts/018e_verify.py
MPLBACKEND=Agg python scripts/018e_verify.py /tmp/018e_quality_timing.png
```

The separate checker imports no experiment code. It compares pseudonyms and decoded hashes against EXP017A, checks archived pairing and ranking digests, trace and parity records, recomputes each R@1 from image counts and validates paired uncertainty, schedule order, timings and decisions. It cannot authenticate raw captions, reconstruct rankings from hit counts or attest to physical execution without private replay. See the [preregistration](018e_holdout_replication.md) for sampling and interval definitions.

## Historical · Authorized private replay

Use a clean full-history checkout at ledger commit `revision-withheld`. The parent implementation `revision-withheld` follows protocol `revision-withheld` and base `revision-withheld`. Verify with `git log -4 --format='%H %s'`.

Follow [EXP018B setup](018b_reproduction.md) for Linux CPU packages, authorized EXP017A gallery including its private mapping, historical assets, path-bearing EXP016C ledger, caches and pinned models (historical reference `../manifests/006a_model_manifest.json`). Restore both EXP018B shards for each of train_75, gallery_75 and gallery_100 (suffixes _0.npy and _1.npy). Replay checks their concatenated features after float64 conversion. EXP008A assets and the MobileNet checkpoint are inherited provenance checks only. Use the recorded versions plus torchvision 0.23.0+cpu, pytest 9.2.0, requests 2.34.2, threadpoolctl 3.6.0 and matplotlib 3.10.8. Keep all private inputs outside Git. Use fresh destinations and preserve paths in the historical ledger. The original v and volatile links point to private RAM storage.

**Historical command from the private checkout**

```text
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=
export PYTHONPATH=${WORK}/exp016a/packages
export PATH=${WORK}/.venv-002/bin:$PATH
w=${WORK}/exp017a
c=${WORK}/exp016c/volatile
d=${WORK}/exp016d/volatile
f=${WORK}/cache/006a_assets
t=${WORK}/cache/008a_assets
cache=${WORK}/tinymind-exp008a/cache
o=${WORK}/exp018e
mkdir -p "$o"
taskset -c 0 python -m pytest -p no:cacheprovider -q tests/test_018e_holdout_replication.py
```

Restore the frozen private 018e_gallery directory if available. Otherwise only the following acquisition command needs network access, the official COCO 2017 annotation archive and permission to access the images. Selection was originally run at the implementation commit. Require identical ledger, schedule and private mapping digest. Acquisition duration may vary. If image availability changes, stop at any mismatch and restore the original files. Never substitute other samples.

**Historical command from the private checkout**

```text
taskset -c 0 python scripts/018e_select.py --archive "$t/annotations_trainval2017.zip" --flickr "$f" --selection "$c/selection.json" --assets "$w/v/018e_gallery" --output "$o/selection"
cmp "$o/selection/018e_index.json" manifests/018e_index.json
cmp "$o/selection/018e_schedule.json" manifests/018e_schedule.json
python - "$o/selection/018e_selection.json" <<'PY'
import json, sys
a, b = [json.load(open(p)) for p in (sys.argv[1], "manifests/018e_selection.json")]
a.pop("elapsed_seconds")
b.pop("elapsed_seconds")
assert a == b
PY
```

The execution command below starts with frozen hashes and private data checks. It verifies old scores before any new retrieval and performs all five rounds in the same process. Original standard output and error were redirected to separate selection and execution logs. Compare the resulting hit counts, rankings and screen with the archive. Latency is host and load dependent. Retain all observations even if the cost verdict changes.

**Historical command from the private checkout**

```text
sha256sum -c manifests/018e_FROZEN_SHA256SUMS
taskset -c 0 python scripts/006a_offline.py experiments/018e_holdout_replication.py \
  --source-cache "$cache/006a" --target-cache "$cache/008a" --source-assets "$f" --target-assets "$t" \
  --mobile ${WORK}/exp016a/assets/mobilenet_v3_small-047dcff4.pth \
  --dino "$f/models/dinov2" --minilm ${WORK}/cache/002/assets/all-MiniLM-L6-v2 \
  --selection "$c/selection.json" --selection-summary results/016c_selection.json \
  --feature-cache "$c/fits" --assets "$w/v/gallery" --baseline "$w/v/018b_complete" --new-assets "$w/v/018e_gallery" --output "$o/complete"
```
