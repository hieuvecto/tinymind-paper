> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · EXP015B reproduction

Start with the frozen protocol, selection commit, exact model manifest and cache hashes recorded in the results. Set up the historical CPU dependencies (Python 3.12, NumPy, SciPy, PyTorch CPU, Transformers, Pillow, threadpoolctl and pytest). Raw data, private caption records, JPEGs and model artifacts are not repository deliverables. Use only authorized copies. Keep numerical caches in private storage.

## Historical · Offline parity and evaluation

From the repository root, set `source_cache` to the verified EXP006A cache and `old_target` to the verified EXP008A cache. Set `new_cache` to numerical DINOv2 and MiniLM files and their manifest from the frozen holdout. Set `freeze` to the recorded ledger commit. It must exist locally. Replaying the exact cached holdout requires those private numerical arrays. No model, dataset, encoder execution, network, or photos are needed in this mode.

**Historical command from the private checkout**

```text
run=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python scripts/006a_offline.py -m pytest -q tests/test_015b_independent_shared_subspace.py
python scripts/006a_offline.py experiments/015b_independent_shared_subspace.py parity \
  --source-cache "$source_cache" --old-target "$old_target" --output "$run/parity"
python scripts/006a_offline.py experiments/015b_independent_shared_subspace.py score \
  --source-cache "$source_cache" --cache "$new_cache" --parity "$run/parity" \
  --freeze "$freeze" --output "$run/evaluation"
sha256sum -c manifests/015b_SHA256SUMS
```

Compare rows and the paired interval to the archived run allowing roundoff, excluding timestamps, path strings, timing and RSS. The historical parity gate uses a 1e-12 absolute tolerance. Use the exact grouping in `015b_groups.csv` to verify the decision from numerical outcomes only: divide hits by five, form paired differences per seed and image, average seed differences, draw 10,000 arrays of image ordinals with NumPy PCG64 151531 and take percentile bounds. The gallery is fixed.

## Historical · Reconstruct the numerical cache

Recreate authorized local copies of the exact original COCO annotation ZIP and the historical Flickr8k private selection. Use their locked source manifests and [EXP008A provenance](008a_reproduction.md). Provide a writable scratch directory with sufficient storage. The selection command needs official HTTPS access and uses the original verified archive and text-free historical indices. A reconstruction must match the frozen accepted IDs/hashes, order and private mapping SHA-256 before encoding. Never replace the committed cohort if resource or provenance limits cause a discrepancy. The decoder and exact local model snapshots must match the recorded setup.

**Historical command from the private checkout**

```text
python scripts/015b_select.py --assets "$run/assets" --flickr "$flickr_assets" \
  --archive "$official_caption_zip" --output "$run/reconstructed_ledger"
cmp "$run/reconstructed_ledger/015b_index.json" manifests/015b_index.json
python scripts/006a_offline.py experiments/015b_independent_shared_subspace.py encode \
  --assets "$run/assets" --dinov2 "$local_dinov2" --minilm "$local_minilm" \
  --parity "$run/parity" --freeze "$freeze" --output "$run/encoded"
```

A regenerated manifest may differ in worker times. Verify the encoder array digests, frozen ledger digest and private mapping digest against the archived run. If files or caches are unavailable, disclose the level that could be verified. Do not infer rights to redistribute the frozen inputs from reproduction instructions.
