> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · Reproduce EXP018B

## Historical · Numerical verification without private data

Use the full PR tree with archived EXP017A and EXP018A evidence, Python assertions enabled and the [recorded dependencies](../results/018b_environment.json). From the repository root run

**Historical command from the private checkout**

```text
sha256sum -c manifests/017a_SHA256SUMS
sha256sum -c manifests/018a_SHA256SUMS
sha256sum -c manifests/018b_SHA256SUMS
python scripts/018b_verify.py
MPLBACKEND=Agg python scripts/018b_verify.py /tmp/018b_quality_latency.png
```

The separate verifier reads recorded traces, hit counts and raw latency measurements. It checks all reference counts, retrieval and training fingerprints, then rebuilds paired inference by sampling per-arm image averages in chunks before subtraction. Timing rows must match the historical order. This checks numerical consistency internally. Observing actual model calls requires the private replay.

## Historical · Full offline replay

Use implementation commit `revision-withheld` in a clean checkout with full history. Follow [EXP018A setup](018a_reproduction.md) for the authorized gallery, JPEGs, pinned encoders, source arrays, exact path-bearing private EXP016C ledger and three cached addition arrays. See model fingerprints (historical reference `../manifests/006a_model_manifest.json`). The inherited input verifier checks the historical EXP008A inputs and MobileNet-Small checkpoint hash. The screening fits only use DINOv2 and MiniLM. No new selection or downloads. Use Linux, CPUs 0 and 1, CPU-only PyTorch and the original versions including torchvision 0.23.0+cpu, pytest 9.2.0, requests 2.34.2 and threadpoolctl 3.6.0.

The original host used these shell variables. Adapt the private roots to your installation, retaining original paths embedded in the training ledger. The v and volatile links pointed to private RAM-backed directories. Ensure both output subdirectories are fresh and keep all private assets out of Git.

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
o=${WORK}/exp018b
mkdir -p "$o"
taskset -c 0 python scripts/006a_offline.py -m pytest -q tests/test_018b_spatial_merge.py
taskset -c 0 python scripts/006a_offline.py experiments/018b_spatial_merge.py \
  --source-cache "$cache/006a" --target-cache "$cache/008a" --source-assets "$f" --target-assets "$t" \
  --mobile ${WORK}/exp016a/assets/mobilenet_v3_small-047dcff4.pth \
  --dino "$f/models/dinov2" --minilm ${WORK}/cache/002/assets/all-MiniLM-L6-v2 \
  --selection "$c/selection.json" --selection-summary results/016c_selection.json \
  --feature-cache "$c/fits" --assets "$w/v/gallery" --private "$w/v/018b_complete" --output "$o/complete"
```

The controller verifies archived files, checks real token shapes and batch agreement, then runs two private shards. Both use the same processing order within each image. Shared prefix computation applies only to offline extraction. The worker exits before the controller runs the single-core benchmark. The measured paths consume original JPEGs for every observation.

The training arrays follow the EXP018A union order. Gallery image ordinals refer to the zero-based EXP017A index. All rates are percentages of patch count excluding CLS. Feature hashes use contiguous float64 bytes, paired fit inputs concatenate text then image bytes, and rank hashes use little-endian int64. To check a replay, use a disposable copy of the final PR tree with the new numerical files from the complete output directory in place of their archived counterparts. Run the numerical verifier there. Checksums apply only to the archive. Wall time, RSS and latency decisions may vary by host.
