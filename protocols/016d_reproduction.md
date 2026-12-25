> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · Reproduce EXP016D offline

Use the exact private EXP016C ledger and cached additions as specified in [EXP016C reproduction](016c_reproduction.md). The historical Small, MiniLM, DINOv2, JPEG and numerical cache inputs are documented in [EXP016A reproduction](016a_reproduction.md). The private EXP016C path-bearing selection must match its archived digest. Use the recorded selection at its original locations or restore the verified asset files at those paths. No new data is drawn in EXP016D.

Acquire the official Large checkpoint only if absent. Verify the exact SHA-256 before loading it. The reproduction uses the pinned CPU versions from the EXP016A–C setup and Linux x86-64 with bubblewrap user namespaces. Supply any separately installed package directory through `PYTHONPATH`. The image-worker allowlist mounts dependency directories, so keep model assets and private data out of those directories.

**Historical command from the private checkout**

```text
curl -fL https://download.pytorch.org/models/mobilenet_v3_large-8738ca79.pth -o "$large"
echo "8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04  $large" | sha256sum -c -
```

With the paths set to the verified local assets, use a fresh private output for learned arrays and a new results directory. The archived run used CPU core 0. Acquisition is separate from the offline measurement below.

**Historical command from the private checkout**

```text
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=
taskset -c "$core" python scripts/006a_offline.py -m pytest -q tests/test_016d_backbone_swap.py
taskset -c "$core" timeout 2400 python scripts/006a_offline.py experiments/016d_backbone_swap.py \
  --source-cache "$source_cache" --target-cache "$target_cache" \
  --source-assets "$source_assets" --target-assets "$target_assets" \
  --mobile "$small" --large "$large" --dino "$dino" --minilm "$minilm" \
  --selection "$exp016c_private_ledger" --selection-summary results/016c_selection.json \
  --feature-cache "$exp016c_private_feature_cache" --private "$private_fits" --output "$new_results"
sha256sum -c manifests/016d_SHA256SUMS
```

The measured setup reused `${WORK}/.venv-002/bin/python`, `PYTHONPATH=${WORK}/exp016a/packages`, cache roots `${WORK}/tinymind-exp008a/cache/{006a,008a}` and source asset roots `${WORK}/cache/{006a_assets,008a_assets}`. Model inputs were the Small checkpoint under `${WORK}/exp016a/assets`, Large at `${WORK}/exp016d/volatile/mobilenet_v3_large-8738ca79.pth`, DINOv2 at `${WORK}/cache/006a_assets/models/dinov2`, and MiniLM at `${WORK}/cache/002/assets/all-MiniLM-L6-v2`. It reused `${WORK}/exp016c/volatile/selection.json` and `${WORK}/exp016c/volatile/fits`. The volatile paths are private RAM-backed storage on the original host. The measured output was `${WORK}/exp016d/run` and the private fit path was `${WORK}/exp016d/volatile/fits`.

## Historical · Verify archived evidence

The check below uses only numerical outputs. It independently reconstructs the registered paired intervals and decisions, checks grouped counts against retrieval summaries, and reconciles the three-way benchmark and isolated rankings. For each comparison, pair by image identity and draw. Divide cluster hit-count differences by five, average over the three locked draws and resample the resulting 200 image differences with 10,000 common PCG64 draws seeded with 61604. Seed ranges in the plot are descriptive. Timing and RSS vary by system and run.

**Historical command from the private checkout**

```text
python scripts/016d_archive.py verify results
XDG_CACHE_HOME="$run/font_cache" MPLCONFIGDIR="$run/mpl_cache" MPLBACKEND=Agg \
  python scripts/016d_archive.py plot results "$run/016d_quality_cost.png"
```
