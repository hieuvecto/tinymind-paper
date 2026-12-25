> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP018B · Can spatial pooling preserve retrieval while reducing CPU latency?

**Overall PASS · Quality PASS · Cost PASS.** Keeping 75% of the patch tokens after block 3 reduced median local JPEG ingestion from 161.78 to 134.19 ms while running all 12 blocks. Recall@1 declined by 0.16 percentage points on the reused COCO gallery.

**Both gates passed narrowly.** The paired 95% interval was [−0.9667, +0.6600] pp. Its lower bound cleared the −1.00 pp margin by 0.0333 pp. The median speed ratio was 1.20558× against a requirement of 1.20×. The result supports the registered screen on this host. The interval includes zero, and the observed recall was lower on every draw. This provides no evidence of improved accuracy.

| Patch retention | Mean R@1 | Difference vs 100% (pp) | Paired 95% CI (pp) | Median ms | p95 ms | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 100% · baseline | 12.31% | — | — | 161.78 | 187.12 | 1.0000× |
| 75% · primary | 12.15% | −0.16 | [−0.9667, +0.6600] | 134.19 | 154.84 | 1.2056× |
| 50% · diagnostic | 11.29% | −1.03 | [−2.2267, +0.1800] | 107.16 | 121.01 | 1.5097× |

The 50% path ran faster, but its interval spans the quality margin. That diagnostic leaves quality inconclusive. All differences use unrounded estimates.

Patch retention, retrieval and latency (historical reference `018b_quality_latency.png`)

| Draw | R@1 at 100% | R@1 at 75% | R@1 at 50% | 75 − 100 (pp) | 50 − 100 (pp) |
|---|---:|---:|---:|---:|---:|
| 61601 | 12.20% | 12.06% | 11.14% | −0.14 | −1.06 |
| 61602 | 12.26% | 12.24% | 11.22% | −0.02 | −1.04 |
| 61603 | 12.48% | 12.16% | 11.50% | −0.32 | −0.98 |

## Measurement and validation

[Baseline parity](018b_parity.json) passed before scoring either pooled condition. All 3,000 EXP018A full-depth counts, three ranking hashes, three training input hashes and 18 summaries matched exactly. All nine conditions completed. Ten targeted tests passed. The separate numerical verifier checked 9,000 grouped outcomes, both paired intervals and all 540 timing observations. No unresolved execution blockers remain.

The [benchmark](018b_timings.csv) used one pinned CPU thread, warm resident weights, batch one and the exact EXP018A timing order. Each path processed 60 shared images with all three heads, with positions balanced by cyclic rotation. It measured local JPEG reading through preprocessing, actual pooling, the full transformer, fitted projection and normalization. Diagnostic hooks were removed and no cached features entered the timed path. The maximum absolute discrepancy against offline projected vectors was below 8e-16.

Each process loaded 88,226,304 DINOv2 parameter bytes and zero buffer bytes. During timing the controller shared one resident model across all paths. Fixed index tensors took 0, 2,568 and 3,080 bytes respectively for 100%, 75% and 50%. Each image projection and mean took 101,376 bytes per fit, with the same amount per text head.

The [completed run](018b_environment.json) took 854.16 seconds wall time, including 778.75 seconds before benchmarking and 75.32 seconds for benchmarking with warmups. Controller and worker used 846.78 and 700.42 CPU seconds and peaked separately at 822,500 and 662,204 KiB RSS. Offline extraction shared blocks 1–3 and ran on two cores concurrently. Training shards took 534.04 and 533.09 seconds, gallery shards 165.60 and 166.16 seconds. MiniLM encoding took 30.71 seconds. The worker exited before timing. Historical cache creation is excluded. Two earlier attempts (historical reference `../logs/018b_preflight_failures.log`) consumed approximately 19 and 529 additional seconds wall time based on filesystem timestamps.

## What actually ran

The pinned DINOv2-Small processor produced 224×224 RGB tensors. The patch convolution used a 14×14 kernel and stride, yielding a 16×16 grid with 384 channels. Explicit raster traversal reproduced the patch embeddings exactly. Prepending one CLS and applying the original positional encoding reproduced the model's embedding sequence.

| Patch retention | Blocks 1–3 | Blocks 4–12 | Merged pairs | Single patches | Final LayerNorm calls |
|---|---:|---:|---:|---:|---:|
| 100% | 257 | 257 | 0 | 256 | 1 |
| 75% | 257 | 193 | 64 | 128 | 1 |
| 50% | 257 | 129 | 128 | 0 | 1 |

Sequence lengths include CLS. The 75% path averaged one horizontal pair per aligned 2×2 tile, alternating top and bottom by tile parity. The 50% path averaged both pairs separately. The input to block 4 was physically shorter for both pooled conditions. No patches were discarded. Singletons and averages remained in order of first source index. Each output received normal downstream attention, regardless of whether it represented one or two original patches.

The execution traces (historical reference `018b_traces.json`) cover the first three gallery images at all three rates, including 108 block calls. Block 4 received exactly the expected values with unchanged CLS. All 12 blocks ran in order and the final LayerNorm ran once. The first eight training and first eight gallery JPEGs gave identical batch-eight and standalone CLS vectors in all 48 comparisons. Labeled-grid and basis-vector tests checked placement, complete coverage and preservation of CLS.

## Data and inference

This is a screen on the reused EXP017A gallery. The input fingerprints (historical reference `018b_inputs.json`) cover the frozen 1,000 COCO images, 5,000 caption queries, pinned encoders, historical feature files and training draws. Each training draw used 800 common Flickr8k images plus 2,400 additions and caption ordinal zero. We fitted a separate 32D direct PLS-SVD projection pair on training data only for each rate and draw. We used stable cosine rankings and one relevant gallery identity per query.

The two contrasts use paired Recall@1 hit differences averaged over five captions and three fixed draws per original image. Both use the same 10,000 bootstrap resamples of 1,000 image identities with replacement, PCG64 seed 61802 and linear percentile endpoints. Gallery negatives and training draws remain fixed. The 50% path has no role in the primary decision. See the [per-image counts](018b_groups.csv), [full retrieval metrics](018b_metrics.csv) and [unrounded contrasts](018b_screen.json).

## Chronology and limitations

The study started from main `revision-withheld`. The [protocol](../protocols/018b_spatial_merge.md) at `revision-withheld` preceded [implementation](../experiments/018b_spatial_merge.py) at `revision-withheld`. The first preflight stopped before extraction because in-memory integer draw keys differed from JSON string keys. Commit `revision-withheld` standardized the keys and retained exact hash comparisons. The next attempt passed every preflight and stopped at training shard serialization because the writer passed a dictionary to NumPy. Commit `revision-withheld` selected the correct per-rate list and added a split, rate and row-order regression test. Both failures preceded gallery scoring. The final run used fresh private paths, repeating extraction. No condition or threshold changed.

The result concerns this fixed horizontal averaging rule at this insertion point, with frozen weights and matched training budgets. It cannot establish performance on unseen cohorts, other pooling policies or adaptive routing. Fixed-gallery intervals omit variability from new training samples and different gallery negatives. CPU speed depends on scheduling, frequency, runtime and filesystem caches. The benchmark excludes startup, text encoding, gallery indexing and search. All paths load the same encoder. No weight-storage benefit follows from shortening the sequence.

See [reproduction instructions](../protocols/018b_reproduction.md), execution log (historical reference `../logs/018b_execution.log`), tests (historical reference `../logs/018b_tests.log`), numerical verification (historical reference `../logs/018b_verify.log`) and checksums (historical reference `../manifests/018b_SHA256SUMS`). Verification is internal. Replaying the model requires authorized private assets.
