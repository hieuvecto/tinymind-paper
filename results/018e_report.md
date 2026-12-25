> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP018E · Fixed horizontal pooling on a new COCO holdout

**Overall PASS.** The locked EXP018B path met the one-point Recall@1 noninferiority margin and the 1.20× image ingestion speed threshold. The quality interval includes zero. This internal replication supports preserving retrieval quality within the specified margin on another COCO gallery. It does not establish improved recall.

Quality difference for the three draws and latency ratio across five rounds (historical reference `018e_quality_timing.png`)

## Selection and historical gate

The [registered protocol](../protocols/018e_holdout_replication.md) preceded implementation and [ledger freeze](../manifests/018e_FROZEN_SHA256SUMS). We used the verified official COCO val2017 annotations and JPEGs. The selection record (historical reference `../manifests/018e_selection.json`) covers the full EXP017A exclusions, including the entire EXP016C training union, and adds EXP017A. EXP018A–D used the same earlier evaluation identities. Historical checks covered 2,912 COCO IDs, 8,964 photo IDs and RGB hashes each, 14,569 annotation IDs and 44,805 normalized caption keys.

Of 5,000 candidates, 2,401 matched historical image or photo IDs and 192 more matched historical captions. PCG64(61851) permuted the remaining 2,407. Of 1,003 proposals, three had caption collisions within the developing gallery. All five historical intersections were empty. The 1,000 accepted images (historical reference `../manifests/018e_index.json`) cover 5,004 annotations and 5,003 normalized keys. Within-image repetition stays clustered. We evaluated the first five eligible captions by annotation ID per image. Exact comparisons cannot exclude near duplicates, shared scenes or pretraining exposure.

The input record (historical reference `018e_inputs.json`) identifies the historical model and feature hashes. We used the unchanged [EXP018B code](../experiments/018b_spatial_merge.py) with frozen DINOv2-Small and MiniLM. Each of three fixed Flickr8k draws supplied 3,200 image and caption-zero pairs to separate 32D direct PLS-SVD fits for full and pooled features. Before new scoring, six training fingerprints, six complete ranking hashes and 6,000 image counts matched EXP018B. Maximum absolute error across the six historical metrics was zero ([parity](018e_parity.json)). No holdout fitting or model selection occurred.

On three probes the traces (historical reference `018e_traces.json`) confirmed a 16×16 grid, 257 tokens through block 3, then 257 or 193 through block 12 and one final norm. Pooling averaged 64 checkerboard-selected horizontal pairs, preserving CLS and the other 128 patches. Block-4 inputs matched exactly. Standalone outputs passed the shared-prefix checks. No alternate pooling arm or depth was evaluated.

## Quality PASS

| Fixed draw | Full R@1 | 75% R@1 | Change (pp) |
|---|---:|---:|---:|
| 61601 | 11.60% | 11.32% | −0.28 |
| 61602 | 11.54% | 11.48% | −0.06 |
| 61603 | 10.96% | 11.22% | +0.26 |
| Mean | 11.367% | 11.340% | −0.027 |

The paired 95% interval was **[−0.707, +0.673] pp**. Its lower endpoint exceeded −1 pp. We resampled 1,000 image identities 10,000 times with PCG64(61852), retaining the five queries and three fixed fits per image. Inference conditions on this gallery and these draws. [Per-image counts](018e_groups.csv) and [per-draw metrics](018e_metrics.csv) include all six conditions. With one relevant image per caption, AP equals reciprocal rank.

## Cost PASS

Latencies in milliseconds. Each row except the pooled row covers 180 paired calls per path. The speed ratio divides the full median by the pooled-token median.

| Round | Full p50 | Full p95 | 75% p50 | 75% p95 | Ratio |
|---|---:|---:|---:|---:|---:|
| 1 | 170.83 | 208.15 | 139.92 | 166.15 | 1.22095× |
| 2 | 172.26 | 202.15 | 143.14 | 166.07 | 1.20341× |
| 3 | 167.26 | 196.95 | 138.72 | 168.09 | 1.20569× |
| 4 | 171.62 | 202.55 | 141.15 | 167.83 | 1.21585× |
| 5 | 170.28 | 201.44 | 139.65 | 165.71 | 1.21934× |
| Pooled | 170.54 | 202.77 | 140.52 | 166.88 | **1.21361×** |

All five rounds cleared 1.20×. The second round exceeded it by only 0.00341×. The [decision](018e_screen.json) uses pooled medians over 900 calls per path. The exploratory paired 95% speed interval was **[1.20846, 1.21925]×**, resampling the 60 images 10,000 times with PCG64(61854) while retaining all rounds and draws. This captures variation across those images conditional on the observed timings. It cannot quantify fresh host loads or hardware variation. The [original EXP018B screen](018b_screen.json) had a −0.160 pp difference and 1.20558× speedup. Different galleries and timing samples preclude interpreting the difference between runs as a method improvement.

The [schedule](../manifests/018e_schedule.json) balanced order per draw after warmup. All [1,800 observations](018e_timings.csv) include local JPEG read and processing, batch-one standalone inference with any merging, centered projection and normalization. No hooks or feature reuse were active in timing. Out-of-timer projection checks had maximum absolute error below 8×10⁻¹⁶. This measures warmed image ingestion only. Search, text encoding and cold loading are outside the timer. All model weights and all 12 blocks remain in use.

## Execution and checks

Selection took 85.24 s. The [offline run](018e_environment.json) used one thread on CPU 0 of an AMD EPYC 9V74, 655.22 s wall, 653.95 s CPU and 768,648 KiB peak RSS. Benchmark time including warmup was 290.93 s. No skipped conditions or discarded rounds. See selection (historical reference `../logs/018e_selection.log`), execution (historical reference `../logs/018e_execution.log`), five tests (historical reference `../logs/018e_tests.log`), separate numerical checks (historical reference `../logs/018e_verify.log`), checksums (historical reference `../manifests/018e_SHA256SUMS`) and [reproduction instructions](../protocols/018e_reproduction.md). Verification was internal. No independent external replay or cross-domain replication is claimed.
