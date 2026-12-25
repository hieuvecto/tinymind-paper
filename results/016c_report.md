> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP016C · Scaling the frozen MobileNet Ridge student

## Primary result

**INCONCLUSIVE.** Expanding the frozen MobileNet Ridge student from 800 to 3,200 training images raised mean text-to-image Recall@1 from **11.50% to 13.03%** on the reused COCO gallery. The paired difference was **+1.53 percentage points** (95% CI **[−0.20, +3.40] pp**). The estimate fell short of +2 pp, and the interval contained both zero and the +2 pp threshold.

| Draw seed | S at 800 | S at 3,200 | Difference |
| --- | ---: | ---: | ---: |
| 61601 | 11.50% | 13.50% | +2.00 pp |
| 61602 | 11.50% | 13.00% | +1.50 pp |
| 61603 | 11.50% | 12.60% | +1.10 pp |

**Quality versus the teacher FAIL.** The frozen DINOv2/MiniLM teacher remained at **19.30%**. The 3,200-image Ridge student was **−6.27 pp** behind it (paired 95% CI **[−10.30, −2.43] pp**). The upper confidence bound fell below the registered −2 pp noninferiority margin.

## Scaling and matched controls

| Training images | Ridge, scaled alpha | Ridge, alpha 1 | Ridge, added targets shuffled | Direct PLS-SVD |
| ---: | ---: | ---: | ---: | ---: |
| 800 | 11.50% | 11.50% | 11.50% | 10.50% |
| 1,600 | 12.07% | 12.17% | 10.07% | 11.17% |
| 3,200 | 13.03% | 12.70% | 8.13% | 12.97% |
| 4,800 | 12.90% | 13.53% | 7.37% | 12.67% |

The 800-image shuffled column denotes the common Ridge reference, with no added targets to shuffle. Every required budget was run. The scaled-alpha mean peaked descriptively at 3,200 in these draws and dipped slightly at 4,800. The fixed-alpha sensitivity reached 13.53% at 4,800, with no registered basis to substitute that operating point for the primary one. The scaling figure (historical reference `016c_scaling.png`) shows the range across draws.

At 3,200, the scaled-alpha student exceeded the added-target shuffle by **+4.90 pp** (paired 95% CI **[+2.50, +7.47] pp**), so correspondence in the added data mattered for this training scheme. S was **+0.07 pp** relative to matched direct PLS-SVD (paired 95% CI **[−2.47, +2.73] pp**) and **+0.33 pp** relative to fixed-alpha Ridge (paired 95% CI **[−0.53, +1.27] pp**). The controls do not establish a unique advantage from distillation over directly aligning the same compact encoder.

## Provenance, controls and reproducibility

The protocol was registered as `revision-withheld` on `revision-withheld`. The eligibility implementation `revision-withheld` preceded selection. The experimental implementation `revision-withheld` preceded any embedding or retrieval computation. The protocol and actual execution use existing model weights and historical artifacts.

The original 800 Flickr8k train images and caption ordinal zero were kept in the EXP016A order. Of 6,000 official train records at pinned revision `c7a02cb487da0eca729e133194b0f842cb578c08`, preflight excluded the original 800 and 136 normalized-caption conflicts. The remaining 5,064 pinned JPEGs matched their source payload checksums and were decoded and checked in deterministic filename order. An additional 71 caption conflicts and one duplicate JPEG were excluded during deduplication. The resulting 4,992 eligible additions supported all four budgets. The three independent draws used 4,952 unique additions across their union.

Overlap checks covered exact Flickr photo IDs, JPEG SHA-256, decoded RGB SHA-256 and normalized captions for the 1,100 historical EXP006A rows and 1,912 COCO ledger images from EXP008A, EXP011A and EXP015B. COCO caption identity and membership came from the pinned official annotation archive only. All 2,000 official Flickr8k dev/test IDs, 10,000 captions and pinned JPEG digests were checked; decoded RGB coverage for those splits was the 300 historically selected rows. This controls known exact overlap across the specified records with no guarantee about near-duplicates, concept overlap or pretrained-data overlap. No new dev/test or COCO cohort was scored.

All 18 historical retrieval metrics, all 600 image-cluster hit counts and all three historical ranking fingerprints matched EXP016A exactly. Each new student was fitted with the original full-data teacher basis. The scaled-alpha models used alpha 1, 2, 4 and 6 at the four budgets with an unpenalized intercept. The fixed-alpha sensitivity used 1 throughout. The shuffled controls preserved all original 800 target assignments and broke only the added pairs. The direct comparator consumed one extra MiniLM caption embedding per added training image; the Ridge student used no extra caption representations. Caption metadata served as an overlap exclusion for all methods.

Paired intervals resampled 200 original COCO image identities 10,000 times with PCG64 seed 61604. Five captions stayed together, and differences across the three fixed training draws were averaged per image before resampling. The interval conditions on the reused gallery, the fixed teacher and the three fixed draws. Shared images across draws and nested budgets do not create independent evaluation units. The study addresses retrieval on this cohort and does not measure functional knowledge transfer or real-service performance.

## Compute, storage and teacher-free inference

| Stage | Work | Elapsed time |
| --- | --- | ---: |
| Eligibility and acquisition | Verify 5,064 candidate JPEGs, including 698,063,622 verified payload bytes | 194.22 s |
| Incremental MobileNet | 4,952 unique addition embeddings | 46.37 s |
| Incremental DINOv2 teacher | 4,952 unique addition embeddings | 665.05 s |
| Incremental MiniLM, direct comparator only | 4,952 caption-zero embeddings | 29.08 s |
| Full offline run | Input verification, parity, embedding, fitting, scoring and isolated replay | 797.80 s |

The offline controller accumulated 1,456.25 CPU seconds and reached 2,980,376 KiB peak RSS. That CPU total excludes the isolated inference workers. Incremental cache sizes were 11,409,536 bytes for MobileNet, 7,606,400 bytes for DINOv2 and 7,606,400 bytes for MiniLM. The teacher cache and encoding were offline costs of learning the heads. The MiniLM addition cache served only the direct comparator. These caches and the JPEGs stayed private.

All three 3,200-image Ridge heads reproduced their full ranking fingerprints when independent workers rebuilt their galleries from the 200 original JPEGs. Each worker was denied access to existing DINOv2 weights, historical and incremental activation caches, and the teacher gallery. The historical MiniLM queries used the same frozen M4 text projection in the parent evaluation path.

The preregistered representative draw 61601 processed each JPEG to its normalized image embedding in a median **10.20 ms** and p95 **13.55 ms** on CPU after warm-up (600 observations, batch size one). The measured image-side deployment occupied **3,909,242 bytes**, fresh-process load took 2.14 s, and peak worker RSS was 297,036 KiB. These measurements cover local JPEG decode, MobileNet preprocessing and encoder, and Ridge projection. The shared MiniLM text pathway and retrieval search are separate. This run did not perform a new matched teacher latency benchmark.

## Evidence

- [Full metrics](016c_metrics.csv), [per-image outcomes](016c_groups.csv), and [paired decisions](016c_screen.json) preserve all 39 condition rows and 7,800 grouped counts. All 15 archived contrasts and intervals were independently recomputed from the counts.
- [Selection and overlaps](016c_selection.json), pinned inputs (historical reference `016c_inputs.json`), [parity](016c_parity.csv), and [shuffle checks](016c_shuffled.json) document the cohort, cache provenance and controls.
- [Environment](016c_environment.json), [stage and deployment costs](016c_cost.json), [fit costs](016c_fit_cost.csv), and [raw image timings](016c_inference_timings.csv) record the CPU run.
- [Reproduction instructions](../protocols/016c_reproduction.md), checksums (historical reference `../manifests/016c_SHA256SUMS`), execution log (historical reference `../logs/016c_execution.log`), verification log (historical reference `../logs/016c_verification.log`) and test log (historical reference `../logs/016c_tests.log`) preserve the replay steps. Six targeted tests passed. There were no remaining execution blockers, skipped budgets or failed historical parity checks.
