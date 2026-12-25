> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · Reproduce EXP012A offline

Run from the repository root with the recorded Python, NumPy, SciPy, threadpoolctl and pytest. Provide local copies of the pinned EXP006A and EXP008A cache files (historical reference `../results/012a_inputs.json`). The run reads only the two manifest/index pairs and MiniLM and DINOv2 numerical arrays. CLIP arrays are neither required nor opened. Numerical arrays and raw assets stay outside new Git commits. No network or encoder runs are used.

**Historical command from the private checkout**

```text
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=
run=$(mktemp -d)
python scripts/006a_offline.py -m pytest -q tests/test_012a_local_pls_correction.py
timeout 1800 python scripts/006a_offline.py experiments/012a_local_pls_correction.py \
  --source-cache "$flickr_cache" --target-cache "$coco_008a_cache" --output "$run/replay"
sha256sum -c manifests/012a_SHA256SUMS
```

The measured run used `${WORK}/tinymind-exp008a/cache/006a` and `${WORK}/tinymind-exp008a/cache/008a`. The CLI refuses a preexisting output directory. Compare new metrics and controls to the archived outputs, ignoring runtime and memory variability, and require the registered archived M4 tolerance.

The primary comparison can be reconstructed without the encoders, caches or retained fit arrays. From `012a_groups.csv`, use the 256-pair rows. For each method and seed, preserve the 200 image ordinals. The `hits_at_1` column sums five caption queries. For `deranged_mean`, that count is averaged across ten individual permutation rows per seed and image. Subtract the baseline or control within image and seed. Divide summed seed differences by 15 and draw 10,000 common arrays of 200 image ordinals with PCG64 seed 121031. The 2.5th and 97.5th percentiles give conditional limits. Use the registered rules on the primary contrast and evaluate the two locality contrasts separately.

Timing columns are for full warm query-batch projection, normalization, applicable correction/search, cosine scores and stable ranking. Cached unit gallery and fitted/index arrays are charged to deployment bytes. Metrics from different derangements are averaged after ranking. `deranged_mean` carries mean repetition times and one active table's footprint. The 800-pair orders reproduce the same fitted-set comparison and do not enter primary inference. Read the experiment provenance, controls and output field descriptions in the [report](../results/012a_report.md).
