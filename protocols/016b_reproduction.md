> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · Reproduce EXP016B offline

Start from the EXP016B implementation commit or its result descendant with the named historical base reachable in Git. Follow [EXP016A's reproduction setup](016a_reproduction.md) for the exact CPU packages, official MobileNet checkpoint, private Flickr8k/COCO selections, verified numerical caches and frozen DINOv2 files. Preserve the original sample identities. The run fails rather than supplying substitute images or cache rows.

Use Linux x86-64, a supported CPU core and bubblewrap with an unprivileged user namespace. Any supplemental `PYTHONPATH` entries must be dependency directories because they are mounted read-only for the isolated image workers. In the recorded run it contained only `${WORK}/exp016a/packages` for the pinned torchvision wheel. The runner uses no network. The compiled package versions and CPU affinity are preserved in the [environment record](../results/016b_environment.json).

**Historical command from the private checkout**

```text
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=
run=$(mktemp -d)
taskset -c "$core" python scripts/006a_offline.py -m pytest -q tests/test_016b_mobilenet_final_stage.py
taskset -c "$core" timeout 3600 python scripts/006a_offline.py experiments/016b_mobilenet_final_stage.py \
  --source-cache "$source_cache" --target-cache "$target_cache" \
  --source-assets "$source_assets" --target-assets "$target_assets" \
  --mobile "$mobilenet_checkpoint" --dino "$dino" \
  --output "$run/results" --private "$run/private"
sha256sum -c manifests/016b_SHA256SUMS
```

The measured run used core 0 and `${WORK}/.venv-002/bin/python`, `${WORK}/tinymind-exp008a/cache/{006a,008a}` for the inputs, `${WORK}/cache/{006a_assets,008a_assets}` for images and the corresponding private selections, and the archived MobileNet checkpoint at `${WORK}/exp016a/assets/mobilenet_v3_small-047dcff4.pth`. The DINOv2 directory was `${WORK}/cache/006a_assets/models/dinov2`. The recorded output and private directories were `${WORK}/exp016b/run` and `${WORK}/exp016b/private`. Keep the output under the private directory out of Git because it includes learned weights, a teacher gallery and a prefix-activation probe. The main feature cache lives only in controller memory.

## Historical · Verify saved evidence without images or models

- Check SHA-256 and the [historical parity table](../results/016b_parity.csv). That parity gate precedes fitting and covers all six metrics and per-image R@1 counts for each historical arm.
- For each experimental arm, count the hits for the 200 image ordinals in `016b_groups.csv` and divide by 1,000. Historical T, S and D are indexed by seed 60611. For T use `student_pairs=0`. For each new paired contrast, difference hit counts within each image and fixed seed, divide by five, then average over seeds. For historical comparisons pair the same archived historical arm with each fitted seed. For interaction difference the paired tuning effects under the two head choices.
- Reconstruct common image draws using `np.random.Generator(np.random.PCG64(162031)).integers(0, 200, size=(10000, 200))`. Calculate the mean within each draw and the 2.5th/97.5th percentiles of the 10,000 means. Compare to the archived estimates and apply the preregistered decision thresholds.
- Recompute image-side warm p50/p95 from the 600 JPEG latencies per arm and compare the deployment-byte totals. Timing, RSS, and mount namespace identifiers vary by run. Compare each isolated rank fingerprint to the corresponding parent T_GELU fit.

The budget plot shows mean Recall@1 by arm with the range across three optimization seeds. The plot is descriptive and the seed range is separate from the paired image-cluster intervals.

To rebuild only the figure with Matplotlib 3.10.8, use the archived CSV.

**Historical command from the private checkout**

```text
MPLBACKEND=Agg python scripts/016b_plot.py results/016b_metrics.csv "$run/016b_budget.png"
```

Run the independent CSV/JSON evidence check without a checkpoint or pixel access.

**Historical command from the private checkout**

```text
python scripts/016b_verify_results.py results
```
