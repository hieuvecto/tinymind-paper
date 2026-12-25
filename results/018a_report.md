> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP018A · How much retrieval quality survives a fixed early exit?

**Overall FAIL · Quality FAIL · Cost PASS.** Stopping DINOv2-Small after block 9 reduced median local image ingestion from 183.56 to 138.92 ms, a 1.32× speedup against the 1.20× requirement. Mean Recall@1 fell from 12.31% to 3.81%. The paired difference was **−8.51 percentage points** (95% CI **−9.91 to −7.11**). Even the upper endpoint falls below the registered −1.00 point quality margin. The observed latency gain therefore fails the joint requirement.

| Depth | R@1 | Difference vs 12 (pp) | Paired 95% CI (pp) | Median ms | p95 ms | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 12 · reference | 12.31% | — | — | 183.56 | 223.96 | 1.00× |
| 9 · primary | 3.81% | −8.51 | [−9.91, −7.11] | 138.92 | 180.86 | 1.32× |
| 6 · diagnostic | 2.01% | −10.31 | [−11.71, −8.93] | 96.25 | 118.49 | 1.91× |

Quality and local ingestion latency with paired intervals (historical reference `018a_quality_latency.png`)

| Fixed draw | R@1 at 12 | R@1 at 9 | R@1 at 6 | 9 − 12 (pp) | 6 − 12 (pp) |
|---|---:|---:|---:|---:|---:|
| 61601 | 12.20% | 3.50% | 2.06% | −8.70 | −10.14 |
| 61602 | 12.26% | 4.04% | 1.86% | −8.22 | −10.40 |
| 61603 | 12.48% | 3.88% | 2.10% | −8.60 | −10.38 |

Differences use unrounded rates. [All nine fits](018a_metrics.csv) include additional retrieval metrics, timings and rank hashes. The [decision record](018a_screen.json) preserves unrounded contrasts. The shorter paths lost retrieval quality in every draw despite fitting a separate direct alignment at each depth.

## Resources and verification

The [offline run](018a_environment.json) took 796.79 s wall time. Preparation through scoring took 717.22 s, including 20.06 s of input verification. Training feature extraction (687.73 s) overlapped gallery extraction and tracing (188.62 s) and text encoding (32.33 s). These times are not additive. The subsequent benchmark including warmup took 79.03 s. Historical cache creation costs are excluded.

The controller used 330.28 CPU seconds and peaked at 857,376 KiB RSS. The training worker used 686.54 CPU seconds and peaked at 646,288 KiB RSS. These are separate process peaks. Each process loaded a complete DINOv2-Small. The timing process retained one shared encoder with 88,226,304 parameter bytes and zero buffer bytes at **every** exit. Each float64 image head adds 101,376 bytes, with the same amount per text head. The benchmark retained all nine fitted pairs of heads.

[Full-depth parity](018a_parity.json) passed before shortened-path scoring. Three training hashes, three rank fingerprints, all 3,000 image-by-draw counts and 18 retrieval summaries matched EXP017A exactly. The largest absolute normalized vector discrepancy across 540 hook-free observations was below 8e-16. All registered conditions completed without skips or unresolved blockers.

Five targeted tests (historical reference `../logs/018a_tests.log`) passed. A separate numerical implementation (historical reference `../scripts/018a_verify.py`) checked the recorded execution traces, reconstructed both intervals and the decisions from 9,000 grouped outcomes and verified timing order and quantiles. This is internal verification. See verification output (historical reference `../logs/018a_verify.log`), [commands](../protocols/018a_reproduction.md) and checksums (historical reference `../manifests/018a_SHA256SUMS`). Full replay depends on authorized private inputs.

## Interpretation and design

This is a screening study on the reused EXP017A gallery. The primary question is whether keeping nine transformer blocks retains Recall@1 within a one-point margin while reducing local image ingestion latency by the registered factor. Block 6 is descriptive and has no vote in that decision. The fixed exits never choose a depth based on an image or retrieval outcome.

The [registered protocol](../protocols/018a_fixed_depth.md) was committed at `revision-withheld`, after main `revision-withheld` and before [implementation](../experiments/018a_fixed_depth.py) `revision-withheld`. The input record (historical reference `018a_inputs.json`) links the pinned DINOv2-Small and MiniLM models, frozen selection, training draws, cached arrays and recomputed features. No raw data or weights are included.

- The three fits per depth used the same 3,200 Flickr8k pairs each. The first 800 pairs were shared, and the remaining 2,400 came from each archived draw. Across draws there were 5,075 unique images. Each fit used caption ordinal zero and separate 32D PLS-SVD projections with training-only centering. We kept the original full-depth training features and computed the earlier taps together.
- The 5,000 COCO captions query 1,000 images by stable cosine rank. All five captions stay with their image. For each depth contrast, the image contribution averages 15 paired hit differences across captions and draws. The two intervals share 10,000 PCG64(61801) resamples of 1,000 image identities with replacement. Gallery negatives and fits remain fixed. The [image counts](018a_groups.csv) suffice to reconstruct the primary statistic.
- The encoder has 12 blocks. For each depth the standalone path runs embeddings, its prefix of blocks and the original final LayerNorm once before selecting CLS. On the first three images pre-hook traces (historical reference `018a_traces.json`) recorded blocks 1–6, 1–9 or 1–12 exactly in order with one final norm call. All nine raw and normalized token comparisons to original forward taps had zero maximum absolute error. The reference used the original last_hidden_state at 12.
- The 60 historical timing images each used all three fitted heads at every depth. The order rotates across images and heads. Batch size was one, with three warmups per depth, one CPU core, one thread and no diagnostic hooks. Every [timed observation](018a_timings.csv) starts with local JPEG reading and ends with the normalized projected vector. Output checks against offline projections occur after the clock stops.

## Limitations

This gallery already informed earlier work. Fixed-gallery resampling cannot measure uncertainty from training on other samples or changing the candidate set. The conditional interval does not establish a result on a new benchmark. The cost gate uses a single host's median ratio and can move with CPU frequency, system load and filesystem caching. The timing excludes startup, text encoding, index construction and search. Every timed exit uses the complete resident checkpoint, so executing fewer blocks provides no evidence of reduced deployment storage. There is no test of learned routing, distillation or transfer of general capabilities here.
