> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · Reproduce EXP016C

Use the archived Git tree, original authorized Flickr8k source and historical COCO assets. This study has one networked acquisition stage and a separate offline CPU measurement stage. Keep all selected JPEGs, private selection data, learned arrays, captions and model weights outside Git.

## Historical · Required inputs

- Use the original EXP006A official split archive, exact pinned repository metadata and original Flickr8k JPEGs as specified in [EXP006A reproduction](006a_reproduction.md).
- Use the historical EXP008A gallery, caption equivalences and cache as specified in [EXP008A reproduction](008a_reproduction.md). Supply the official pinned `annotations_trainval2017.zip` used in EXP008A, EXP011A and EXP015B. Those three frozen ledgers provide exclusion metadata. EXP015B embeddings are unnecessary.
- Use pinned MiniLM and DINOv2 with exact digests from `manifests/006a_model_manifest.json`. Use the pinned MobileNet CPU build and checkpoint from [EXP016A reproduction](016a_reproduction.md). For recorded dependency versions and CPU affinity see the EXP016C environment record.
- Use Linux x86-64 with bubblewrap and unprivileged user namespaces for the student-only verification. Expose only runtime dependencies via `PYTHONPATH`. Choose a private storage area with at least 1.5 GiB for acquisition and small feature caches. The measured workspace used a private RAM-backed path due to its overlay quota. That area is volatile.

## Historical · Acquisition and scoring

Set the variables below to authorized local paths. Use new destinations for each run. `$private` and `$run` themselves may be prepared in advance; the experiment's private fit/cache directory and scored output directory must be new.

**Historical command from the private checkout**

```text
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=

timeout 3600 python scripts/016c_select.py --flickr-assets "$flickr_assets" \
  --annotations "$coco_annotations_zip" --private "$private" --output "$run/selection"

python scripts/006a_offline.py -m pytest -q tests/test_016c_ridge_scaling.py
taskset -c 0-2 timeout 3600 python scripts/006a_offline.py experiments/016c_ridge_scaling.py \
  --source-cache "$source_cache" --target-cache "$target_cache" \
  --source-assets "$flickr_assets" --target-assets "$coco_assets" \
  --mobile "$mobile" --dino "$dino" --minilm "$minilm" \
  --selection "$private/selection.json" --selection-summary "$run/selection/016c_selection.json" \
  --private "$private/fits" --output "$run/results"
sha256sum -c manifests/016c_SHA256SUMS
```

The original run used `${WORK}/.venv-002/bin/python`, `PYTHONPATH=${WORK}/exp016a/packages`, and local numerical caches under `${WORK}/tinymind-exp008a/cache/{006a,008a}`. Historical Flickr8k and COCO assets were `${WORK}/cache/006a_assets` and `${WORK}/cache/008a_assets`. DINOv2 was in `${WORK}/cache/006a_assets/models/dinov2`, MiniLM in `${WORK}/cache/002/assets/all-MiniLM-L6-v2` and MobileNet at `${WORK}/exp016a/assets/mobilenet_v3_small-047dcff4.pth`. The selection and private arrays used `${WORK}/exp016c/volatile`, a private link to RAM-backed storage, with archived numerical summaries written to workspace disk.

Moving the JPEG pool changes path strings in the private ledger and thus its full file hash. The selected payload ledger and independent draw fingerprints use stable identities and hashes and should match. The pipeline verifies the actual local ledger hash before scoring. Compare timing and RSS with host variability in mind. The historical rank fingerprint and grouped outcomes, the new image membership, and the methods' cached representations are independently identified in the evidence.

## Historical · Numerical verification without images

Use per-image counts in `016c_groups.csv`. The 800-pair arm for each historical method is keyed under draw 60611 and shared by the three new draws. For the primary contrast, subtract the 800-pair S counts from the matching image counts of S at 3,200 for each of the three draws. Divide by five and average within image. Use `np.random.Generator(np.random.PCG64(61604)).integers(0,200,size=(10000,200))` to index the common image-level difference vector. Recompute the mean and the 2.5th and 97.5th percentiles of the sampled means. Follow the same procedure with teacher, paired shuffle, direct and fixed-alpha controls. The seed range in the figure is descriptive and differs from the image-cluster interval.

**Historical command from the private checkout**

```text
python scripts/016c_archive.py verify results
XDG_CACHE_HOME="$run/font_cache" MPLCONFIGDIR="$run/mpl_cache" MPLBACKEND=Agg \
  python scripts/016c_archive.py plot results "$run/016c_scaling.png"
```
