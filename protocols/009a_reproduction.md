> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · EXP009A offline reproduction

The fixed protocol (historical reference `009a_semantic_region_prediction.md`) was committed at `revision-withheld` before encoding or scoring. The replay verifies the checked intervention, four numerical arrays, region index, original COCO image ordering and exact EXP008A MiniLM caption cache. It has no encoder inference or weight dependency.

## Historical · Retrain and score without teacher weights

Use Python 3.12 and the CPU Torch environment in the EXP007A setup (historical reference `007a_reproduction.md`). Run from the repository root:

**Historical command from the private checkout**

```text
for manifest in manifests/SHA256SUMS manifests/0*_SHA256SUMS; do
  sha256sum -c "$manifest" --quiet || exit
done
run_dir=$(mktemp -d)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 BLIS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HOME="$run_dir/empty-hf" MPLCONFIGDIR="$run_dir/mpl" XDG_CACHE_HOME="$run_dir/xdg"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME"
python scripts/006a_offline.py -m pytest -q
python scripts/006a_offline.py experiments/009a_semantic_region_prediction.py --output "$run_dir/replay"
python scripts/verify_009a_replay.py --reference results --replay "$run_dir/replay"
```

The evaluator refuses an existing output directory, invalid intervention data, inconsistent image ordering, changed caption or region bytes. Rank-incompatible fit configurations are skipped and written to CSV. When encoding or the remaining time leaves the primary incomplete, the associated screen is unevaluated. The verifier ignores elapsed time and peak RSS, using `1e-12` absolute tolerance for retrieval/gates and `2e-6` for float32 loss and prediction diagnostics.

## Historical · Rebuild and reverify the encoder cache

To regenerate the image cache, use the exact verified EXP008A COCO images in the existing assets layout and the original pinned DINOv2-small processor and safetensors from EXP006A. See [EXP008A asset reconstruction](008a_reproduction.md) for COCO provenance and [EXP006A](006a_reproduction.md) for model preparation. Keep raw images and weights outside Git. MiniLM caption vectors come from their prior numerical cache and do not need re-encoding.

In the pinned EXP006A/008A encoder environment, set `assets` to the directory containing `images/train` and `images/val`, and `weights` to the local `models/dinov2` directory. All expected revisions, file sizes and SHA-256 digests are checked by code.

**Historical command from the private checkout**

```text
new_region_cache=$(mktemp -d)
python scripts/006a_offline.py scripts/009a_encode_regions.py \
  --assets "$assets" --weights "$weights" --output "$new_region_cache/regions"
python scripts/006a_offline.py experiments/009a_semantic_region_prediction.py \
  --cache "$new_region_cache/regions" --output "$new_region_cache/eval"
```

The encoder compares row-major patch embeddings to the actual convolution grid. Each photo's processor runs once, before any masking. The zero mask is applied to a clone of normalized pixels before the context model's first operation. The mandatory intervention (historical reference `../cache/009a/009a_intervention.json`) checks actual masked spatial tokens and pooled context under hidden-only pixel perturbations and verifies that the unmasked teacher target changes. Encoder wall times and RSS can vary by platform. The archived cache is the numerical reference for the retrieval replay.

## Historical · Artifact definitions

- Region cache (historical reference `../cache/009a/009a_cache_manifest.json`) stores image-major, quadrant-minor rows. It includes full-image targets, masked-image visible context means, masked-image visible boundary means and isolated teacher targets. Intervention evidence (historical reference `../cache/009a/009a_intervention.json`) stores no image tensors. Forward records count full-image, masked-context and isolated image views and batch calls separately from intervention work.
- Source provenance (historical reference `../manifests/009a_sources.json`) records the exact historical cache, COCO data ledger and DINOv2 files. Caption ordinal 0 maps to row `5 * image_row` of the verified EXP008A MiniLM array.
- Per-seed metrics (historical reference `../results/009a_metrics.csv`), quadrant rows (historical reference `../results/009a_quadrants.csv`) and learning curves (historical reference `../results/009a_curves.csv`) identify every fit size, method and seed. All retrieval scores use one correct image in a 200-image gallery of the same quadrant. Positional predictors producing a fixed output within a quadrant therefore reach analytic chance for Recall@1.
- PCA costs (historical reference `../results/009a_pca_cost.csv`) report the shared projection/fit cost and bytes once per seed and image budget. Per-method storage counts measured trained parameters in their native dtype, without optimizer state. Evaluation costs (historical reference `../results/009a_cost.json`) separate current image encoding, historical caption encoding, fit and query resource use. The isolated teacher diagnostics (historical reference `../results/009a_isolated.csv`) use original 384d teacher vectors and do not enter predictor fitting or gate decisions.
- Aggregate metrics (historical reference `../results/009a_aggregate.csv`) include sample SD across fitting seeds. Decision JSON (historical reference `../results/009a_screen.json`) stores both gates and bootstrap intervals. Each draw resamples the 200 val image clusters, preserving four region queries per image and the pairing of methods and fit seeds.
