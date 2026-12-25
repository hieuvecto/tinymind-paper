> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · Reproduce EXP015A

Run from the project root with an authorized local copy of the unchanged EXP006A and EXP008A numerical caches. See [protocol](015a_shared_latent_subspace.md). No data download, encoder inference or original samples are needed. The test suite uses synthetic arrays. The experiment uses archived numerical embeddings under the respective source access and cache terms.

The recorded environment is in `results/015a_environment.json`. Python 3.12, NumPy, SciPy, CPU Torch (imported by the historical cache helper), Matplotlib, threadpoolctl and pytest are sufficient for this path. Torch does not train a model here. Run with writable disposable caches, no network and controlled threads:

**Historical command from the private checkout**

```text
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
work=$(mktemp -d)
export MPLCONFIGDIR="$work/mpl" XDG_CACHE_HOME="$work/xdg"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
python scripts/006a_offline.py -m pytest -q tests/test_015a_shared_latent_subspace.py
python scripts/006a_offline.py experiments/015a_shared_latent_subspace.py \
  --source-cache /authorized/archive/cache/006a \
  --target-cache /authorized/archive/cache/008a \
  --output "$work/replay"
sha256sum -c manifests/015a_SHA256SUMS
```

Use local paths in the two cache arguments. The run refuses a preexisting output directory. The checksums verify archived files in the current checkout. Compare new numerical results to the archived rows and compare the exact lock and decisions. Runtime, paths and RSS can differ. Historical parity must match at absolute tolerance 1e-12. Because near cosine ties can change order across different software or hardware, report any nonmatching metric rather than altering the locked protocol.

- `015a_inputs.json` records the historical file fingerprints and the fixed release base.
- `015a_validation.csv` contains out-of-fold Flickr8k trials. `015a_selection.json` contains the locked selections and pair/fold fingerprints written before COCO read/scoring. `015a_skipped.csv` preserves invalid ranks and reasons.
- `015a_parity.csv` compares all six endpoints per historical seed at the original 256/64 condition.
- `015a_metrics.csv` records the full evaluated COCO grid. Fit times include both train-only decompositions and the method-specific fit. Per-condition peak RSS is cumulative process high-water memory, not an isolated allocator measurement. CCA deploys fused projections that incorporate whitening.
- `015a_primary_groups.csv` contains five-caption hit counts per gallery image ordinal for the seed-level primary arms. Average counts within each seed and image, difference against the locked baseline, then average fixed seeds per image. Replay PCG64 15061 with 5,000 draws of 200 image ordinals and percentile limits as in the protocol.
- If interrupted, keep the run directory. CSV rows are flushed as measured and no restart should overwrite them. Use a separate output path for a replay.
