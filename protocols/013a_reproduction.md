> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · EXP013A offline reproduction

Run from the repository root with the recorded Python and dependencies. Use authorized local EXP006A and EXP008A numerical caches; no raw data, network, encoders or EXP015B inputs are needed. The expected permitted files are in the input record (historical reference `../results/013a_inputs.json`). The experiment refuses a pre-existing output path. Pin the following environment variables for tests and scoring.

**Historical command from the private checkout**

```text
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=
work=$(mktemp -d)
python scripts/006a_offline.py -m pytest -q tests/test_013a_collective_alignment.py
timeout 1800 python scripts/006a_offline.py experiments/013a_collective_alignment.py \
  --source-cache "$flickr_cache" --target-cache "$coco_008a_cache" --output "$work/replay"
sha256sum -c manifests/013a_SHA256SUMS
```

The original run used the archived `${WORK}/tinymind-exp008a/cache/006a` and `${WORK}/tinymind-exp008a/cache/008a` directories on CPU. Compare the 36 exact archived parity values, the full per-seed retrieval table, model checks and paired decision. Allow the registered 1e-12 for floating-point score parity and apply the registered rule for ties. Runtime, RSS and local file paths can vary.

For a numerical decision replay from [grouped hit counts](../results/013a_groups.csv), retain the 200 original COCO image ordinals. Difference the hit counts of the two methods within seed and image. Sum seed differences and divide by 15 (three seeds times five queries). With PCG64 seed 131031, draw 10,000 arrays of 200 image indices with replacement. Average per-image effects within each draw and take 2.5th and 97.5th percentiles. Reuse those indices for collective minus shuffled Z. Conditional inference applies to the same gallery and fixed fitted seeds. The 800-pair permutations are consistency checks.

The [control record](../results/013a_controls.json) includes full-set order checks, two-view parity, covariance/eigensolve diagnostics, Z-only derangement fingerprints and before/after removal checks. The clean inference payload consists of the two means and two projection matrices. The [environment record](../results/013a_environment.json) separates cache verification and total CPU/wall time. Fit, projection, retrieval and retained bytes are recorded per row. Process RSS covers memory for the cache and computation and is not a measurement of deployed memory.
