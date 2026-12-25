> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · Reproduce EXP018A

## Historical · Numerical checks with no private data

Use the full PR tree and the archived CPU Python environment. The verifier is separate from the experiment and imports no encoder or scoring code. It compares EXP017A and EXP018A evidence, rebuilds Recall@1 from counts, resamples arm-level image means in chunks, checks every timing position and reconstructs both decisions and the joint rule. Run from the repository root with Python assertions enabled.

**Historical command from the private checkout**

```text
sha256sum -c manifests/017a_SHA256SUMS
sha256sum -c manifests/018a_SHA256SUMS
python scripts/018a_verify.py
MPLBACKEND=Agg python scripts/018a_verify.py /tmp/018a_quality_latency.png
```

The numerical check reads recorded traces and ranking fingerprints. To observe actual block execution and regenerate ranks, use the private workflow below. No external reviewer execution is implied.

## Historical · Full offline replay

Start from implementation commit `revision-withheld` in a clean checkout with complete history. Provision the verified [EXP017A private gallery and assets](017a_reproduction.md), [EXP016C private ledger and three cached addition arrays](016c_reproduction.md) and the [original numerical caches](016a_reproduction.md). Preserve the recorded paths embedded in the private EXP016C ledger. The inherited input validator also checks EXP008A and the Small checkpoint digest. Neither is used to train or score a depth. No acquisition or new selection takes place. Supply the pinned models (historical reference `../manifests/006a_model_manifest.json`) and Linux CPU runtime in [environment](../results/018a_environment.json), with torchvision 0.23.0+cpu, pytest 9.2.0, threadpoolctl 3.6.0 and requests 2.34.2 as in EXP016D. Use an offline environment with access to logical CPUs 0 and 1.

The following shell settings reflect the original private host. The v and volatile paths reference RAM-backed directories. Set the scratch paths for your installation. Use fresh destinations for both private and numerical outputs. Never commit private arrays, captions, JPEGs, weights or the path list.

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
o=${WORK}/exp018a
mkdir -p "$o"
taskset -c 0 python scripts/006a_offline.py -m pytest -q tests/test_018a_fixed_depth.py
taskset -c 0 python scripts/006a_offline.py experiments/018a_fixed_depth.py \
  --source-cache "$cache/006a" --target-cache "$cache/008a" --source-assets "$f" --target-assets "$t" \
  --mobile ${WORK}/exp016a/assets/mobilenet_v3_small-047dcff4.pth \
  --dino "$f/models/dinov2" --minilm ${WORK}/cache/002/assets/all-MiniLM-L6-v2 \
  --selection "$c/selection.json" --selection-summary results/016c_selection.json \
  --feature-cache "$c/fits" --assets "$w/v/gallery" --private "$w/v/018a" --output "$o/run"
```

The script starts the training feature worker on CPU 1 and waits for it to exit before scoring and benchmarking on CPU 0. Training paths are ordered by original prefix then sorted additions in the draw union. Fingerprints of floating arrays use contiguous float64 bytes, pair hashes concatenate text then image, and rank hashes use little-endian int64. Per-image rows use zero-based ordinals into the frozen EXP017A index. Compare the replay with the archived results by depth, draw and ordinal. For a fresh numerical check use the final PR tree in a disposable checkout and copy only the new 018a output files into its results directory. Checksums refer to the original archive. Latency, CPU time, memory and even cost decisions may vary on another host.
