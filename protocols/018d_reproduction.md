> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · EXP018D reproduction

## Historical · Check the numerical archive

Use the final PR tree, with assertions enabled, from the repository root. The verification script is separate from the experiment and does not import the fitting, feature extraction or scoring pipeline. It checks recorded execution controls, aligns the original results to EXP018C, computes Recall@1 from counts, resamples all nine arm totals in chunks and reconstructs gaps after aggregation. These internal checks cannot replace access to the private inputs for model replay.

**Historical command from the private checkout**

```text
for stage in 017a 018a 018b 018c 018d
do
  sha256sum -c "manifests/${stage}_SHA256SUMS" || exit 1
done
python scripts/018d_verify.py
MPLBACKEND=Agg python scripts/018d_verify.py /tmp/018d_orientation_gap.png
```

Each row in 018d_groups.csv identifies a fixed draw and zero-based EXP017A gallery ordinal. Its nine condition columns hold counts out of five captions. For a gap, subtract vertical counts from horizontal per row, then sum across draws by image. Resampling 1000 such sums gives an integer hit difference out of 15000, divided by 150 for percentage points. Use the same samples when comparing two gaps. The screen file reports ordered draw effects for 61601, 61602, 61603.

## Historical · Offline model replay

Use a full-history clean checkout at implementation commit `revision-withheld`. See [EXP018C reproduction](018c_reproduction.md), the pinned models (historical reference `../manifests/006a_model_manifest.json`) and [environment](../results/018d_environment.json). Use the historical CPU packages on Linux with access to cores 0 and 1, including torchvision 0.23.0+cpu, requests 2.34.2, threadpoolctl 3.6.0 and pytest 9.2.0. Preserve the absolute paths in the EXP016C private ledger. The shared input verifier checks EXP008A and the MobileNet checkpoint as provenance dependencies. Only DINOv2-Small and MiniLM features enter the fits.

Supply the authorized EXP017A private gallery and source assets. Restore both EXP018B shards for train_50, gallery_50 and gallery_100 and both EXP018C shards for train_vertical and gallery_vertical. The controller checks the digests of their concatenations after conversion to float64. These files and the original training caches contain the untransformed features. No transformed images, model files or private arrays belong in the repository.

The following shell settings describe the original host. Adapt the private roots while preserving verified membership. The v and volatile links refer to private RAM-backed directories. Choose fresh private and output destinations.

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
o=${WORK}/exp018d
mkdir -p "$o"
taskset -c 0 python scripts/006a_offline.py -m pytest -q tests/test_018d_orientation_gap.py
taskset -c 0 python scripts/006a_offline.py experiments/018d_orientation_gap.py \
  --source-cache "$cache/006a" --target-cache "$cache/008a" --source-assets "$f" --target-assets "$t" \
  --mobile ${WORK}/exp016a/assets/mobilenet_v3_small-047dcff4.pth \
  --dino "$f/models/dinov2" --minilm ${WORK}/cache/002/assets/all-MiniLM-L6-v2 \
  --selection "$c/selection.json" --selection-summary results/016c_selection.json \
  --feature-cache "$c/fits" --assets "$w/v/gallery" --baseline "$w/v/018b_complete" --vertical "$w/v/018c" --private "$w/v/018d" --output "$o/complete"
```

Each process runs one intervention on training and gallery images in the historical order. The original training prefix is followed by sorted unique addition indices. The batched prefix is reused in memory across three suffixes, and each set of float32 CLS features is saved privately. The input evidence hashes the contiguous float64 arrays used for fitting and evaluation. Pair digests concatenate training text then image bytes. Ranking fingerprints use little-endian int64.

Check the replay in a disposable copy of the final PR tree with the new result files substituted for the archived EXP018D files. Run the numerical verifier there. The archived checksums are for the original evidence only. CPU timings and peak memory may vary.
