> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · EXP006A reproduction

The [fixed protocol](006a_flickr8k_alignment.md) was committed at `revision-withheld` after the preceding change merged and before measuring retrieval. The numeric replay uses four checked frozen representation arrays and a text-free index. The cache manifest binds them to the two source manifests. No network access, weights, raw image files, captions or model packages are needed for this replay.

## Historical · Numeric replay on CPU

Use Python 3.12. The versions below match the run. The tests additionally use Pillow to import the source-selection helpers.

**Historical command from the private checkout**

```text
python -m venv /tmp/tinymind-006a-replay-venv
. /tmp/tinymind-006a-replay-venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8 threadpoolctl==3.6.0 pytest==9.2.0 Pillow==13.0.0
sha256sum -c manifests/006a_SHA256SUMS
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 BLIS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
run_dir=$(mktemp -d)
export MPLCONFIGDIR="$run_dir/matplotlib" HF_HOME="$run_dir/empty-hf"
python scripts/006a_offline.py -m pytest -q tests/test_006a_flickr8k_alignment.py
python scripts/006a_offline.py experiments/006a_flickr8k_alignment.py \
  --cache cache/006a --output "$run_dir/replay"
python scripts/verify_006a_replay.py --reference results --replay "$run_dir/replay"
```

Use a fresh directory per run. The evaluator refuses to overwrite measurements. It verifies cache paths, bytes, checksums, shape, dtype, split boundaries, caption groups, and finite nonzero rows before computing retrieval. Timing and peak RSS depend on the machine. The recorded and replayed figures use the same Matplotlib and bundled font settings. Different renderer builds can produce different PNG bytes.

## Historical · Re-create encoder cache from permitted inputs

Follow the original [Flickr8k use terms](https://hockenmaier.cs.illinois.edu/Framing_Image_Description/KCCA.html) before fetching the dataset. Keep all raw photos and caption text in the private working directory. [Dataset provenance](../manifests/006a_dataset_manifest.json) records the verified original archive hash, official split sizes, caption positions, and exclusion counts. Model provenance (historical reference `../manifests/006a_model_manifest.json`) includes the official revisions and file digests. Source ledger (historical reference `../manifests/006a_source_ledger.json`) accounts for the public source files and MiniLM model card. The original run reused MiniLM assets verified by the EXP002 manifest.

In a Python 3.12 virtual environment with the replay dependencies above, install CPU Torch and the frozen encoder libraries. Work in a fresh private directory. An existing verified MiniLM snapshot can be passed to all three encoder preparation commands by setting `minilm` to its path.

**Historical command from the private checkout**

```text
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
python -m pip install transformers==4.55.4 safetensors==0.8.0 tokenizers==0.21.4 huggingface-hub==0.36.2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 BLIS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
run_dir=$(mktemp -d)
assets="$run_dir/assets"
minilm="$assets/models/minilm"
python scripts/006a_fetch_source_files.py --assets "$assets" --minilm "$minilm"
python scripts/006a_prepare_inputs.py --assets "$assets" --output-dir "$run_dir/inputs"
python scripts/006a_offline.py scripts/006a_verify_models.py \
  --assets "$assets" --minilm "$minilm" --output "$run_dir/inputs/006a_model_manifest.json"
python scripts/006a_offline.py scripts/006a_encode.py \
  --assets "$assets" --minilm "$minilm" --inputs "$run_dir/inputs" --output "$run_dir/cache"
cp "$run_dir/inputs/006a_index.json" "$run_dir/cache/"
python scripts/006a_offline.py experiments/006a_flickr8k_alignment.py \
  --cache "$run_dir/cache" --output "$run_dir/evaluation"
```

The source script fetches pinned file metadata first and checks Git blob or published LFS SHA-256 for the pinned inputs it downloads. The prepare step compares the repack's entire text index to the original split archive and fetches only selected candidate photos. Preprocessing uses the pinned slow image processors and standard RGB decoding, with bicubic resizing and a 224×224 center crop. DINOv2 first resizes the shortest edge to 256, and CLIP to 224. MiniLM uses masked mean pooling and a 256-token limit with L2 normalization. CLIP uses native image and text projections and L2 normalization. Frozen weights run on CPU in inference mode. CLIP's verified official binary is converted to safetensors before inference and checked tensor by tensor. The original numerical cache is the reference on this branch. Regeneration can vary with Pillow, BLAS, CPU, and PyTorch kernels.

## Historical · Measurement definitions

- The fit/scoring CSV records shared centered PCA fit time once per seed/fit size in the evaluator and repeats the value on relevant rows. Its shared projection time covers fit and held-out projection for both modalities at that dimension. Do not sum either column over duplicated rows. Scoring time includes cosine scores and stable sorting. Total evaluator time also includes metrics, bootstrap, figures and writes.
- Reported bytes for each mapping count the two float64 PCA means and basis matrices, plus any dense mapping and applied fitted scale. Ridge has a matrix and uses its fixed identity scale. PCA-only carries the projection parameters. The random map also uses the paired Procrustes scale and reports the cost of obtaining it.
- The embedding ledger records each worker's peak process RSS in KiB and encoding time excluding model/processor load. Workers ran sequentially, so their peak RSS values are individual maxima. CLIP image and text workers load the same checkpoint separately. Replay peak RSS has its own scope.
- Cache storage counts four uncompressed float32 `.npy` files with headers, with the index and cache manifest sizes also recorded separately.
- Chance has one independent uniform permutation per query in each direction, with `SeedSequence([60621, direction_code, 2])`. The analytic chance field uses the actual gallery size and each query's number of relevant candidates.
- The aggregate averages fitting seeds on a shared test set. Standard deviations are sample SD across those seeds. Percentile intervals use 5,000 shared image-level bootstrap resamples with seed 60631, treating each test image and its five caption queries as one cluster. They quantify test-set variation conditional on the fits. CLIP and chance each have one ranking run per direction.
