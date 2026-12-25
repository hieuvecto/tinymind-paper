> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP016A · Compact image encoder feature distillation

## Retrieval quality and image-target supervision

**Quality FAIL.** At 32 dimensions, the distilled MobileNetV3-Small reached **11.50%** Recall@1 on the reused COCO gallery. The frozen DINOv2 M4 teacher reached **19.30%**. The difference was **−7.80 percentage points** (paired percentile 95% CI **[−11.90, −3.80] pp**). The upper bound fell below the registered −2 pp noninferiority margin.

| Arm | R@1 | R@5 | R@10 | MRR | mAP | Median first rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T · Frozen DINOv2 M4 teacher | 19.30% | 47.60% | 59.40% | 0.32382 | 0.32382 | 6 |
| S · MobileNet with teacher image targets | 11.50% | 34.20% | 47.00% | 0.23036 | 0.23003 | 12 |
| D · Direct MobileNet M4 | 10.50% | 31.50% | 48.00% | 0.21776 | 0.21742 | 11 |
| C · MobileNet with teacher-basis text targets | 9.30% | 30.00% | 44.20% | 0.20072 | 0.20038 | 14 |
| SHUFFLED · MobileNet with deranged teacher image targets | 1.10% | 2.70% | 5.00% | 0.03455 | 0.03454 | 92 |

| Distillation contrast | Absolute R@1 difference | Paired 95% CI |
| --- | ---: | ---: |
| S − D | +1.00 pp | [−1.50, +3.60] pp |
| S − C | +2.20 pp | [0.00, +4.30] pp |
| S − SHUFFLED | +10.40 pp | [+7.00, +14.00] pp |

The shuffled control shows that preserving paired information mattered. The lower bounds against the direct and matched-head controls did not exceed zero, so the registered screen did not establish added value from teacher image targets. C retains indirect teacher supervision through the teacher's text basis. S trains a Ridge head on top of a frozen pretrained backbone.

## Integrity and experimental scope

All 800 Flickr8k training JPEGs and 200 COCO evaluation JPEGs matched the original encoded-file and decoded RGB fingerprints. Numerical cache provenance, row order and caption membership were verified against the EXP006A and EXP008A manifests. All six frozen M4 retrieval summaries matched the EXP015A reference exactly (registered absolute tolerance 1e-12). No evaluation samples were used in fitting or selection. The original 1,000 queries retained the historical image order, multi-positive relevance and stable ties.

Selection used Flickr8k-only validation, grouped by image in three folds with 267, 267 and 266 validation images respectively. The teacher basis was refit on the training portion of each fold. S selected alpha 1 and C selected alpha 10. The shuffled arm used alpha 1 and the registered permutation had zero fixed points. All five arms were completed without a skipped condition. The bootstrap resampled the 200 original COCO image identities in 10,000 common draws with five captions kept together. Uncertainty is conditional on the fixed gallery and the single fixed set of fits.

The first implementation-test attempt exposed a floating-point equality assertion and an unavailable Landlock syscall. The test now uses a floating-point tolerance and the final run used a bubblewrap mount namespace for stronger, measurable filesystem separation. These issues were resolved before any candidate scoring. Six final targeted tests passed.

The starting revision was `revision-withheld`. The [registered protocol](../protocols/016a_compact_encoder_distillation.md) was committed at `revision-withheld` before the [implementation](../experiments/016a_compact_encoder_distillation.py) at `revision-withheld` and the measured execution. Input hashes, source order, holdout-free validation, fit fingerprints and historical parity are in the input record (historical reference `016a_inputs.json`), [validation rows](016a_validation.csv), [training lock](016a_training_lock.json) and [parity table](016a_parity.csv).

## Image ingestion efficiency

**Efficiency PASS.** The student processed a local JPEG in a median of **10.25 ms**, versus **162.73 ms** for the teacher, a **15.88×** median speedup on this CPU. The image-side deployment occupied **3,909,242 bytes** versus **88,328,372 bytes**. **Replacement is not recommended** under the registered joint rule because quality failed.

| Measurement | Teacher T | Student S |
| --- | ---: | ---: |
| Warm image latency p50 | 162.73 ms | 10.25 ms |
| Warm image latency p95 | 186.87 ms | 13.57 ms |
| Fresh-process model/processor/head load | 3.85 s | 1.73 s |
| Peak worker RSS | 527.3 MiB | 291.5 MiB |
| Frozen backbone parameters and buffers | 88,226,304 B | 3,756,752 B |
| Image projection or Ridge head arrays | 101,632 B | 152,320 B |
| Preprocessing metadata | 436 B | 170 B |
| Total image-side deployment | 88,328,372 B | 3,909,242 B |

Each arm used batch one, one CPU core, one Torch intra-op and inter-op thread and one BLAS thread. Both processed the same 200 local JPEGs with a full untimed warmup then three alternating timed passes. Each of the 600 per-arm timings includes JPEG decode, model preprocessing, encoder and projection. Cold load starts after worker invocation and before ML library imports. OS page caches were uncontrolled. Deployed bytes cover the actual inference tensor state, image head arrays and preprocessing metadata. The MobileNet classifier is removed. Library installations, raw checkpoint packaging and the gallery cache are excluded from those image-side totals.

An independent student image worker rebuilt the gallery from JPEGs with a private mount namespace. The parent first confirmed the presence of three probe artifacts. For the child, the DINOv2 weights, DINOv2 activation cache and teacher gallery were all inaccessible. All student ranks reproduced exactly when scored with the same projected MiniLM queries. The maximum gallery-coordinate difference between the two student paths was 5.55e-16. The [decision record](016a_screen.json) records the isolation and parity evidence.

Both arms retain the same MiniLM text encoder and frozen M4 text projection. The pinned MiniLM model/tokenizer bundle is 91,336,289 manifest bytes. The shared text projection is 101,376 bytes. The 1,000 cached projected queries occupy 256,000 bytes. The prior EXP008A MiniLM cache build took 11.31 s for 2,280 caption rows under its original batched setup. Warm cached search over the full 1,000-query by 200-image gallery took median 7.55 ms for T and 7.04 ms for S, including embedding normalization, cosine scoring and stable ranking. Neither the JPEG-ingestion speedup nor the image-side deployment reduction includes common text costs.

The registered run took 165.77 s wall time on an AMD EPYC 9V74 host. The parent controller used 15.29 CPU s, excluding workers. MobileNet load and source encoding took 8.00 s. Reusing the DINOv2 cache, the full teacher basis fit took 0.15 s and grouped validation plus the final other fits took 1.01 s. Distillation requires teacher supervision offline. The historical EXP006A DINOv2 cache build encoded 1,100 images in 109.58 s under that experiment's batching. This is provenance for the consumed training cache, separate from the matched CPU ingestion comparison.

## Reproduction and limitations

- [Condition metrics](016a_metrics.csv) and [per-image hit counts](016a_groups.csv) preserve all five retrieval arms. [Raw image timings](016a_image_timings.csv) and [cost summary](016a_cost.json) preserve all six timing passes and deployment accounting.
- [Environment metadata](016a_environment.json), execution log (historical reference `../logs/016a_execution.log`), test log (historical reference `../logs/016a_tests.log`) and post-run numerical checks (historical reference `../logs/016a_verification.log`) record the measured run and checks.
- [Reproduction instructions](../protocols/016a_reproduction.md) and SHA-256 checksums (historical reference `../manifests/016a_SHA256SUMS`) specify the inputs, commands and archived artifacts.

No execution blockers remained. The results are exploratory on a previously evaluated cohort and a single fixed training set. The timing comparison covers local JPEG image ingestion on one CPU configuration. The study did not estimate new-gallery generalization, architecture-wide distillation performance, functional knowledge transfer or service-level acceleration.
