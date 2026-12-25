**EXP018F is historical INCONCLUSIVE and unavailable for public numerical replay.** The image counts and timing observations are withheld pending redistribution clarification. The independently generated schedule records the plan alone.

> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · EXP018F reproduction

## Historical · Check archived evidence

From the results commit with Python assertions enabled, NumPy and Matplotlib 3.10.8, run the following.

**Historical command from the private checkout**

```text
sha256sum -c manifests/018f_SHA256SUMS
sha256sum -c manifests/018f_FROZEN_SHA256SUMS
python scripts/018f_verify.py
MPLBACKEND=Agg python scripts/018f_verify.py /tmp/018f_quality_timing.png
```

The verifier uses no pipeline imports. It checks the ledger and published overlap records against EXP017A/E, historical input and ranking fingerprints, probe records, R@1 from all image counts, schedule and ordered measurement coverage, projection errors, quantiles, ratios, intervals and decisions. It resamples grouped outcomes directly and checks the speed interval one image-cluster sample at a time. This is an internal consistency check. Revalidating all raw exclusions or computing rankings requires private source access.

## Historical · Private replay

Use a full-history checkout. Verify chronological order with `git log -4 --format='%H %s' revision-withheld`.

| Stage | Commit |
|---|---|
| Main | revision-withheld |
| [Registration](018f_flickr30k_holdout.md) | revision-withheld |
| Implementation and tests | revision-withheld |
| Frozen gallery and schedules | revision-withheld |

Use authorized copies of the [EXP018E inputs](018e_reproduction.md), including the 018e_gallery directory and private.json, both EXP018B train_75 shards, Flickr8k metadata and original text archive, COCO 2017 annotation archive, path-bearing EXP016C selection and caches, model files (historical reference `../manifests/006a_model_manifest.json`) and legacy EXP008A and MobileNet provenance dependencies. Only DINOv2-Small and MiniLM enter the evaluation. Use the [recorded Linux CPU environment](../results/018f_environment.json) with torchvision 0.23.0+cpu, pytest 9.2.0, requests 2.34.2 and threadpoolctl 3.6.0. Preserve the paths embedded in historical ledgers. The original private v and volatile locations used RAM storage. Use fresh output paths and a private filesystem with sparse file support. Do not stage any private files.

At the implementation commit set the original shell variables, adjusting private paths where appropriate. The original host used $o/v as a symlink to a private tmpfs directory. Create an equivalent empty directory or link first.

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
o=${WORK}/exp018f
mkdir -p "$o"
taskset -c 0 python -m pytest -p no:cacheprovider -q tests/test_018f_flickr30k_holdout.py
```

Only acquisition requires network access. See the [source pins](018f_flickr30k_holdout.md). A pinned source.csv may already exist, as in the original preflight. Otherwise the selector acquires it. It also checks all 8000 Flickr8k images against pinned file checksums, fetching missing files. The Flickr30k reader verifies the entire LFS ZIP in 8 MiB ranges, comparing the central directory before and after streaming. The private sparse file contains only selected byte ranges and the directory. Its own hash will differ from the original ZIP. Proposed JPEGs are read with ZIP CRC validation. Files outside the annotated pool and macOS metadata are ignored.

**Historical command from the private checkout**

```text
taskset -c 0 python scripts/018f_select.py --archive "$t/annotations_trainval2017.zip" --flickr "$f" --selection "$c/selection.json" --assets "$o/v" --output "$o/selection"
```

At the ledger commit, require a clean tracked tree. Compare reconstructed records before offline replay. If restoring the exact verified private gallery directly, skip acquisition and the comparison of acquisition outputs. The runner always authenticates the private mapping, image payloads, RGB, frozen ledger and timing plan.

**Historical command from the private checkout**

```text
set -e
cmp "$o/selection/018f_index.json" manifests/018f_index.json
cmp "$o/selection/018f_schedule.json" manifests/018f_schedule.json
python - "$o/selection/018f_selection.json" <<'PY'
import json, sys
a, b = [json.load(open(p)) for p in (sys.argv[1], "manifests/018f_selection.json")]
a.pop("elapsed_seconds")
b.pop("elapsed_seconds")
assert a == b
PY
```

The following offline invocation uses one process on CPU 0. It reconstructs EXP018E gallery features and training projections, verifies historical parity, scores the new gallery once and runs five rounds. Logs capture stdout and stderr. The first 1000 encoded images in the log are historical. The second 1000 are the new holdout.

**Historical command from the private checkout**

```text
sha256sum -c manifests/018f_FROZEN_SHA256SUMS
taskset -c 0 python scripts/006a_offline.py experiments/018f_flickr30k_holdout.py \
  --source-cache "$cache/006a" --target-cache "$cache/008a" --source-assets "$f" --target-assets "$t" \
  --mobile ${WORK}/exp016a/assets/mobilenet_v3_small-047dcff4.pth \
  --dino "$f/models/dinov2" --minilm ${WORK}/cache/002/assets/all-MiniLM-L6-v2 \
  --selection "$c/selection.json" --selection-summary results/016c_selection.json \
  --feature-cache "$c/fits" --assets "$w/v/018e_gallery" --baseline "$w/v/018b_complete" --new-assets "$o/v" --output "$o/complete"
```

Compare new outputs in $o/complete to archived groups and rank digests on the results branch. Times and resource consumption may vary with host load. Preserve all rounds regardless of outcome. Never replace the frozen benchmark based on replay performance.
