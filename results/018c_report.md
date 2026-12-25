> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP018C · Does adaptive pairing improve 50% patch pooling?

**Overall FAIL.** At the same token budget, fixed horizontal pairing had higher Recall@1 and lower median ingestion latency than the adaptive rule. Adaptive pooling reached 10.21% versus 11.29% for horizontal, a paired difference of **−1.07 percentage points** (95% CI −1.91 to −0.23). Its median local ingestion time was 117.63 ms versus 115.23 ms for horizontal.

| Registered gate | Decision | Evidence |
|---|---|---|
| Benefit over horizontal | FAIL | The entire paired interval was below zero. |
| Quality versus full | INCONCLUSIVE | −2.10 pp, 95% CI [−3.40, −0.85]. The interval crosses the −1 pp margin. |
| Speed versus full | PASS | 1.4906× exceeds 1.40× and falls short of the aspirational 1.50×. |

Adaptive beat fixed vertical by **+4.29 pp** (95% CI +3.15 to +5.44). Horizontal beat adaptive on all three draws. The strong dependence on orientation leaves no basis for claiming an adaptive advantage here. The benefit failure determines the joint result regardless of the vertical control.

Retrieval and CPU timing with paired intervals (historical reference `018c_quality_latency.png`)

| Draw | Full R@1 | Horizontal R@1 | Adaptive R@1 | Vertical R@1 | Adaptive − horizontal (pp) | Adaptive − full (pp) | Adaptive − vertical (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 61601 | 12.20% | 11.14% | 10.06% | 5.72% | −1.08 | −2.14 | +4.34 |
| 61602 | 12.26% | 11.22% | 10.18% | 5.70% | −1.04 | −2.08 | +4.48 |
| 61603 | 12.48% | 11.50% | 10.40% | 6.34% | −1.10 | −2.08 | +4.06 |
| Mean | 12.31% | 11.29% | 10.21% | 5.92% | −1.07 | −2.10 | +4.29 |

Differences use unrounded rates. Before adaptive scoring, [both references](018c_parity.json) matched all 6,000 historical hit counts, six ranking hashes, six paired training hashes and 36 summary values exactly. All 12 conditions completed. The separate numerical verifier reproduced the three contrasts and decisions from 12,000 per-image counts. No unresolved execution blockers remain.

## How often did the rule switch orientation?

| Split | Tiles | Horizontal | Vertical |
|---|---:|---:|---:|
| 5,075 unique training images | 324,800 | 180,461 (55.56%) | 144,339 (44.44%) |
| 1,000 gallery images | 64,000 | 36,578 (57.15%) | 27,422 (42.85%) |

The per-image diagnostics (historical reference `018c_choices.csv`) recorded zero ties, zero absolute score gaps at or below 1e-6 and zero clamped norms. No numerical instability was observed. Synthetic tests also exercised zero vectors and ties, which select horizontal.

## Runtime overhead

| Arm | JPEG p50 / p95 (ms) | Pairing and pooling p50 / p95 (ms) | Full / arm median | Exploratory paired 95% CI |
|---|---:|---:|---:|---:|
| Full | 175.34 / 215.66 | 0.006 / 0.007 | 1.0000× | — |
| Horizontal | 115.23 / 147.12 | 0.171 / 0.333 | 1.5216× | [1.4960, 1.5411] |
| Adaptive | 117.63 / 160.07 | 0.741 / 1.381 | 1.4906× | [1.4705, 1.5213] |
| Vertical | 116.93 / 148.07 | 0.175 / 0.374 | 1.4996× | [1.4679, 1.5224] |

The adaptive step added **0.570 ms** to median pooling time versus horizontal. The difference in whole-path medians was **+2.400 ms** (+2.08%) versus horizontal and +0.706 ms versus vertical. Stage medians are not additive. The full path's nested timer measures the identity branch. No causal attribution of the whole latency difference to pairing alone is justified.

The [720 timings](018c_timings.csv) came from the same 60 EXP018B images and three heads per arm, after three warmups per arm. Each arm occupied each order position 15 times per draw. One pinned thread processed one JPEG at a time without hooks, cached features or preselected image choices. All timed projection errors were below 1e-14. Exploratory speed intervals use 10,000 common PCG64(61804) image-cluster resamples, preserving all three heads and all arms for each sampled image and recomputing the ratio of pooled medians. The cost gate uses the observed ratio.

The [CPU run](018c_environment.json) took 790.14 s wall time, including 690.05 s before benchmarking and 99.83 s for timing with warmups. Controller and worker used 780.57 and 595.82 CPU seconds with separate peak RSS of 859,512 and 695,108 KiB. Training extraction on the two cores took 475.79 and 478.02 s concurrently, gallery extraction 117.39 and 116.22 s, and MiniLM encoding 31.71 s. Original cache construction is excluded. The worker exited before timing. Each process loaded 88,226,304 image encoder parameter bytes and zero buffer bytes. The timing process shared one model across arms, with three 2,048-byte index tensors, 101,376 bytes per fitted image head and the same per text head.

## Execution and parity

This screen followed the study from main `revision-withheld`. [Registration](../protocols/018c_adaptive_pairing.md) at `revision-withheld` preceded [implementation](../experiments/018c_adaptive_pairing.py) at `revision-withheld`. The input record (historical reference `018c_inputs.json`) links the original training union, frozen COCO ledger, cached representations and pinned encoders.

Each path starts with a 224×224 RGB crop, a 16×16 raster of original patch embeddings and a leading CLS. The traces (historical reference `018c_traces.json`) record all 144 block calls on three gallery images across four paths. Full uses 257 tokens throughout. The other paths use 257 tokens in blocks 1–3 and 129 in blocks 4–12, then one original final LayerNorm. An independent tile loop exactly reproduced the input to block 4, including unchanged CLS. Synthetic checks verified that each patch enters one pair, with outputs ordered by first raster index.

For each 2×2 tile the adaptive rule chooses vertical only when its two cosine similarities sum to more than the horizontal sum. The scoring uses float32 L2 normalization with a 1e-8 denominator floor. Pooling averages the original block-3 vectors. The first eight training images and first eight gallery images yielded exact agreement across 1,024 batch-versus-single orientation decisions and 64 CLS comparisons. Each timed adaptive call recomputed all choices, with the corresponding mask digest checked after timing.

We reused the full and horizontal training and gallery features after digest checks. Only offline extraction for the new paths shared a prefix. Each arm used its own 32D PLS-SVD refit for each of the three EXP018B draws. Every draw contained 3,200 Flickr8k pairs, using caption ordinal zero with frozen MiniLM. On the reused EXP017A gallery, all 5,000 caption queries use the original stable cosine ranking. The primary estimates average paired differences over five captions and three fits within each of 1,000 images. We used 10,000 common PCG64(61803) resamples of image identities with fixed fits and gallery negatives. See [counts](018c_groups.csv), [metrics](018c_metrics.csv) and [unrounded decisions](018c_screen.json).

## Limits

This reused gallery can support screening only. The retrieval intervals condition on the fitted heads and the candidate set. They do not include uncertainty from different training cohorts or new galleries. The orientation control addresses only one possible explanation. The study does not test other matchings, learned routing or encoder training.

Timing covers local JPEG loading, preprocessing, transformer execution, actual pairing and pooling, and the centered and normalized image projection. It excludes startup, query encoding, indexing and search. One host's latency measurements depend on load, memory behavior and CPU frequency. Resampling the 60 measured images does not capture variation between runs or machines. All paths use the same encoder weights.

For evidence and commands see tests (historical reference `../logs/018c_tests.log`), execution (historical reference `../logs/018c_execution.log`), verification (historical reference `../logs/018c_verify.log`), checksums (historical reference `../manifests/018c_SHA256SUMS`) and [reproduction instructions](../protocols/018c_reproduction.md). The independent numerical calculation is internal. Full replay requires authorized private assets.
