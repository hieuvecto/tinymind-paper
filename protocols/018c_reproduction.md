> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · EXP018C reproduction

## Historical · Numerical checks

Use the final PR tree. The independent calculation in the verification script imports no model or experiment code. It compares both historical references, checks grouped hit counts, recomputes paired differences from per-arm image means in chunks, replays the timing order and reconstructs all decision gates. These are internal checks of saved evidence. They do not reproduce model execution or establish external validation.

**Historical command from the private checkout**

```text
sha256sum -c manifests/017a_SHA256SUMS
sha256sum -c manifests/018a_SHA256SUMS
sha256sum -c manifests/018b_SHA256SUMS
sha256sum -c manifests/018c_SHA256SUMS
python scripts/018c_verify.py
MPLBACKEND=Agg python scripts/018c_verify.py /tmp/018c_quality_latency.png
```

## Historical · Authorized source replay

Use a clean full-history checkout of implementation commit `revision-withheld`. See the [protocol](018c_adaptive_pairing.md), [runtime](../results/018c_environment.json), pinned model manifest (historical reference `../manifests/006a_model_manifest.json`) and [EXP018B input setup](018b_reproduction.md). Use Linux x86-64 with logical cores 0 and 1, the recorded CPU versions, torchvision 0.23.0+cpu, pytest 9.2.0, threadpoolctl 3.6.0 and requests 2.34.2.

Restore the EXP017A private JPEG/caption mapping, historical JPEGs and cached inputs named by EXP018B. Preserve absolute paths embedded in the EXP016C ledger. The inherited verifier checks the historical MobileNet-Small checkpoint and EXP008A inputs. Only MiniLM and DINOv2-Small are used for retrieval here. Supply the two EXP018B shards each for train_50, gallery_50 and gallery_100 in the baseline directory. If necessary reconstruct them with the original EXP018B workflow. Concatenate in shard order and convert to float64 for comparison with the archived hashes. No precomputed adaptive masks are used.

These are the measured shell settings and private paths. The volatile and v links point to RAM-backed directories on the original machine. Adapt roots to your installation. Use new output paths and keep the private array shards, paths, raw images, text and weights outside Git.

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
o=${WORK}/exp018c
mkdir -p "$o"
taskset -c 0 python scripts/006a_offline.py -m pytest -q tests/test_018c_adaptive_pairing.py
taskset -c 0 python scripts/006a_offline.py experiments/018c_adaptive_pairing.py \
  --source-cache "$cache/006a" --target-cache "$cache/008a" --source-assets "$f" --target-assets "$t" \
  --mobile ${WORK}/exp016a/assets/mobilenet_v3_small-047dcff4.pth \
  --dino "$f/models/dinov2" --minilm ${WORK}/cache/002/assets/all-MiniLM-L6-v2 \
  --selection "$c/selection.json" --selection-summary results/016c_selection.json \
  --feature-cache "$c/fits" --assets "$w/v/gallery" --baseline "$w/v/018b_complete" --private "$w/v/018c" --output "$o/complete"
```

The main process checks assets, geometry and batch agreement. It extracts the first 2536 training and 500 gallery images on core 0. A second process handles the remaining images on core 1 and exits before the benchmark. Choice rows use zero-based indices into the training union or the sorted gallery. Each mask digest hashes 64 row-major Boolean bytes with vertical encoded as 1. Group rows use the same gallery ordinals. Pair hashes concatenate train text then image features as contiguous float64. Rank hashes use little-endian int64.

For numerical checks on a replay, use a disposable PR checkout with the new output files in place of the corresponding archived results. The checksums apply to the original archive. Latency, cost decisions and RSS can vary by system. The bootstrap conditions on the fixed fits, fixed gallery and the measured timing subset.
