> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP016D · Frozen MobileNetV3 backbone swap

## Retrieval decisions

**Primary INCONCLUSIVE.** At 3,200 Flickr8k pairs, MobileNetV3-Large Ridge reached **12.60%** mean COCO Recall@1 versus **13.03%** for Small Ridge. The paired difference was **−0.43 percentage points** (95% CI **[−3.03, +2.10] pp**). The observed difference fell short of the preregistered +2 pp target, and the upper bound still reached that target.

| Fixed draw | Small Ridge | Large Ridge | Large − Small | Small direct | Large direct | Large shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 61601 | 13.50% | 13.00% | −0.50 pp | 12.40% | 15.50% | 8.50% |
| 61602 | 13.00% | 12.40% | −0.60 pp | 12.80% | 14.40% | 7.50% |
| 61603 | 12.60% | 12.40% | −0.20 pp | 13.70% | 15.70% | 8.10% |
| Fixed-draw mean | 13.03% | 12.60% | −0.43 pp | 12.97% | 15.20% | 8.03% |

**Quality versus DINOv2 FAIL.** The unchanged teacher reached **19.30%** Recall@1. Large Ridge was **−6.70 pp** behind it (paired 95% CI **[−10.67, −2.97] pp**). The upper bound fell below the −2 pp noninferiority margin.

| Secondary contrast | Paired R@1 difference | Paired 95% CI |
| --- | ---: | ---: |
| Large Ridge − Large direct | −2.60 pp | [−5.20, 0.00] pp |
| Large Ridge − Large added-target shuffle | +4.57 pp | [+2.00, +7.30] pp |

Pairing the added teacher targets with their source images improved retrieval relative to shuffling those targets. Direct Large PLS-SVD had the higher observed score, with a paired interval whose upper endpoint for Ridge minus direct rounded to zero. This comparison gives no advantage for image-target Ridge over direct alignment. Direct PLS-SVD used caption ordinal zero and its own fitted text projection on all 3,200 pairs, including 2,400 additional captions. Ridge used the original teacher text basis and zero additional caption embeddings. The two frozen student encoders have pooled widths of 576 (Small) and 960 (Large), so the registered comparison covers this specific backbone and weights swap, with feature width and pretraining effects left unresolved.

Each paired interval keeps five captions in their original image cluster and averages the three paired training-draw differences within image. The 95% percentile intervals use 10,000 common PCG64 draws seeded with 61604 and condition on the reused gallery and fixed training draws. The six metrics for every condition, including median rank, are in the [condition-level CSV](016d_metrics.csv).

## Protocol and data fidelity

The starting revision was `revision-withheld`. The [protocol commit](../protocols/016d_mobilenet_backbone_swap.md) `revision-withheld` preceded the implementation commit `revision-withheld` and execution. The EXP016C ledger, cached features, both checkpoint identities and original image fingerprints were verified before scoring. Each draw reused the original 800 pairs and its exact 2,400-image addition prefix. The union contains 4,275 distinct additions. We encoded 800 original source images, the 4,275 distinct additions and the unchanged 200-image test gallery once each with Large. We reused the EXP016C DINOv2 and MiniLM caches. Frozen MobileNet weights used the same verified V1 preprocessing for both backbones.

Historical parity passed for all 42 metrics, all 1,400 per-image counts and all seven ranking fingerprints before Large computation. The direct and shuffled Large controls followed the existing EXP016C fit and shuffle rules. No COCO fit, new sampling or architecture tuning was performed.
## Matched CPU cost and standalone inference

**Cost PASS.** Large JPEG ingestion was **9.09× faster** than DINOv2 at p50 and used **13.86%** of its image-side deployment bytes. These clear the registered thresholds of at least 5× speedup and at most 25% of the teacher's bytes. Large did not qualify as a replacement candidate because it failed the separate quality gate. Small had lower measured latency and a smaller footprint than Large. The quality/cost figure (historical reference `016d_quality_cost.png`) shows the seed range for student retrieval, not a confidence interval.

| Measurement | DINOv2 | Small | Large |
| --- | ---: | ---: | ---: |
| Local JPEG p50 | 167.02 ms | 10.05 ms | 18.38 ms |
| Local JPEG p95 | 199.44 ms | 12.35 ms | 22.14 ms |
| Fresh-worker load | 4.33 s | 1.84 s | 1.82 s |
| Reported process peak RSS | 710,708 KiB | 297,524 KiB | 321,232 KiB |
| Backbone parameters and buffers | 88,226,304 B | 3,756,752 B | 11,985,776 B |
| Projection and head arrays | 101,632 B | 152,320 B | 253,696 B |
| Preprocessing metadata | 436 B | 170 B | 170 B |
| Total image deployment | **88,328,372 B** | **3,909,242 B** | **12,239,642 B** |

Each model processed the same 200 JPEGs at batch one on one CPU core. The timer includes decode, preprocessing, model, projection and normalization. One full warmup was followed by three Latin-square passes and 600 observations per model. Both student timing heads used preregistered draw 61601. Fresh-worker load includes runtime imports and model initialization. OS caches were uncontrolled, and reported peak RSS covers the worker process including startup. The shared MiniLM text projection and cached retrieval search are outside these image costs. No end-to-end application speedup was measured.

For all three draws and both backbones, fresh student workers rebuilt the COCO gallery from JPEGs with the teacher weights, three teacher activation caches and teacher gallery inaccessible. All six complete rank fingerprints matched the parent evaluation path. The measured run used **323.52 s wall time**, **128.03 controller CPU seconds** excluding workers, and a controller peak RSS of **710,708 KiB**. Small replay load and encoding took 10.62 s, and new Large load and encoding took 93.17 s. The private Large addition pool cache used 16,416,128 bytes. The study reused historical teacher and text features with no incremental teacher or MiniLM encodes.

## What EXP016A–D establishes

| Experiment | Result on the reused gallery | Interpretation |
| --- | --- | --- |
| [016A](016a_report.md) | Small Ridge reached 11.50% R@1 against 19.30% for DINOv2 and ingested images 15.88× faster in that benchmark. | A compact CPU path was feasible, but its retrieval quality failed the noninferiority gate. |
| [016B](016b_report.md) | Last-block tuning added +0.03 pp at 800 pairs (95% CI [−0.20, +0.27] pp). All tested heads improved with more distinct pairs from 200 to 800. | This tuning schedule failed the registered +2 pp improvement rule. Student exposure mattered more among the factors examined. |
| [016C](016c_report.md) | At 3,200 images, Small Ridge gained +1.53 pp over 800 (95% CI [−0.20, +3.40] pp). Its scaled-alpha mean was 12.90% at 4,800 images. | The 3,200-pair scaling result was inconclusive. Small still failed quality against DINOv2. |
| 016D | Switching from Small to Large at 3,200 pairs changed Ridge R@1 by −0.43 pp (95% CI [−3.03, +2.10] pp). | The backbone swap was inconclusive for improvement. Large passed the cost gate and failed quality versus DINOv2. |

Across these studies, relatively fast CPU ingestion did not close the observed retrieval gap to DINOv2. Increasing the number of distinct training examples helped at smaller budgets, while evidence for the gain above 800 remained inconclusive under the locked scaling decision. These experiments are conditional on reused historical retrieval cohorts. They do not identify a universal compact-model capacity limit or demonstrate functional knowledge transfer.

## Reproducibility evidence

- [Metrics](016d_metrics.csv), [image-cluster outcomes](016d_groups.csv) and [paired decisions](016d_screen.json) record all 16 arms and draws, four paired intervals and the gate outcomes. The numerical check rebuilt the results from 3,200 per-image counts.
- Input fingerprints (historical reference `016d_inputs.json`), [historical parity](016d_parity.csv), and [shuffle checks](016d_controls.json) document membership and integrity. [Fit costs](016d_fit_cost.csv) distinguish the head fits and caption budgets.
- [All 1,800 image latencies](016d_image_timings.csv), [costs](016d_cost.json) and [environment](016d_environment.json) record the measured benchmark. Execution log (historical reference `../logs/016d_execution.log`), five passing tests (historical reference `../logs/016d_tests.log`) and separate numerical verification (historical reference `../logs/016d_verification.log`) cover the completed run.
- [Offline reproduction](../protocols/016d_reproduction.md) and SHA-256 checksums (historical reference `../manifests/016d_SHA256SUMS`) specify the executable verification commands and archived inputs. No execution blockers or skipped conditions remained.
