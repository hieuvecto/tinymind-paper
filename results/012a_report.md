> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP012A · Local latent alignment with a nearest-neighbor correction to PLS-SVD

## Primary decision

**FAIL under the registered practical-improvement rule.** At 256 Flickr8k training pairs and 32 dimensions, the query-local residual correction raised mean Recall@1 from 13.400% to 13.467%. The absolute improvement was +0.067 percentage points (paired percentile 95% CI [−0.933, +1.067] pp). The upper bound fell below the prespecified +2 pp threshold. The interval also includes zero.

| Flickr8k seed | Frozen M4 R@1 | Local R@1 | Global R@1 | Deranged mean R@1 | Local − M4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 60611 | 12.70% | 13.50% | 12.90% | 12.60% | +0.80 pp |
| 60612 | 13.00% | 13.20% | 13.50% | 12.85% | +0.20 pp |
| 60613 | 14.50% | 13.70% | 14.50% | 14.01% | −0.80 pp |
| Fixed-seed mean | 13.400% | 13.467% | 13.633% | 13.153% | +0.067 pp |

Local minus global was −0.167 pp (95% CI [−1.167, +0.800] pp). Local minus the ten-derangement mean was +0.313 pp (95% CI [−0.560, +1.190] pp). The registered locality attribution criterion was not met.

| 256-pair condition | R@5 | R@10 | MRR | mAP |
| --- | ---: | ---: | ---: | ---: |
| Frozen M4 | 36.87% | 48.67% | 0.24803 | 0.24780 |
| Disabled | 36.87% | 48.67% | 0.24803 | 0.24780 |
| Local | 36.33% | 48.47% | 0.24814 | 0.24770 |
| Global | 36.77% | 48.43% | 0.24932 | 0.24910 |
| Deranged mean | 36.30% | 47.83% | 0.24533 | 0.24502 |

At 800 source pairs, representative seed 60611 yielded R@1 of 19.30% for frozen M4, 18.40% for local, 19.70% for global and 19.08% for the deranged mean. Local declined by 0.90 pp. The other 800-pair orders fit the same source set and were consistency checks. This secondary condition did not enter the primary decision.

## Provenance, controls and statistics

The [registered protocol](../protocols/012a_local_pls_correction.md) was committed at `revision-withheld`, followed by the implementation at `revision-withheld` before scoring. The starting revision was `revision-withheld`. The cache fingerprints (historical reference `012a_inputs.json`) identify the exact archived Flickr8k EXP006A and COCO EXP008A inputs. Only the MiniLM and DINOv2 numerical arrays and their manifest/index inputs were read. The fits and correction used source pairs. The evaluation used the same 1,000 captions and 200 COCO validation images in their archived order. No target fit or encoder inference was performed.

Frozen M4 reproduced all 36 archived metric values exactly before candidate scoring, with maximum absolute error zero and registered tolerance 1e-12. Correction-disabled gallery ranks matched M4 exactly. All 60 derangements had zero fixed points. Batch-versus-single-query checks showed zero rank or neighbor mismatches across all 84 checked seed/size/method runs, with maximum cosine discrepancy 9.99e-16. The 28 full-set reordering checks passed with zero observed rank differences and maximum score discrepancy 4.00e-14. No registered configurations were skipped or failed. The primary hypothesis failed its decision threshold.

The bootstrap uses 10,000 common draws of 200 image clusters, keeping five captions together and averaging over the three fixed seeds. The point estimates and intervals for all three contrasts were independently recomputed from the saved grouped counts within the same execution environment. That internal post-run check reproduced the archived summaries within 1e-15 and reconciled all 90 R@1 rows. It did not refit any method or score any additional query.

## CPU and deployed footprint

The recorded run used one BLAS thread, 19.62 s wall time and 20.27 CPU s. Peak process RSS was 203,164 KiB (198.4 MiB), including verification and execution. Average M4 fit time across the primary seeds was 80.0 ms. Local correction setup averaged 0.73 ms. The 800-pair representative fit took 142.7 ms and local setup took 1.96 ms. See the [environment record](012a_environment.json) for hardware and library versions.

| Condition | 256-pair warm ms | 256-pair deployed bytes | 800-pair warm ms | 800-pair deployed bytes |
| --- | ---: | ---: | ---: | ---: |
| Frozen M4 | 8.44 | 253,952 | 8.27 | 253,952 |
| Disabled | 8.82 | 253,952 | 8.11 | 253,952 |
| Local | 21.08 | 387,072 | 59.52 | 669,952 |
| Global | 8.58 | 254,208 | 8.33 | 254,208 |
| Deranged mean | 22.29 | 387,072 | 56.73 | 669,952 |

Warm times cover the complete 1,000-query cached retrieval path, including projection, cosine scoring, sorting and neighbor search where applicable. The 256-pair column averages per-seed medians of three timed runs. The 800-pair column uses seed 60611. Deployed bytes include the means, projection arrays, cached gallery and applicable residual data. The local method adds 133,120 bytes at the primary size and took roughly 2.5 times the M4 warm path on this host. Deranged bytes represent one active table. These measurements exclude encoder inference and cold asset retrieval.

## Evidence and limitations

- [Condition-level metrics](012a_metrics.csv) contain 90 rows, including each derangement and its per-seed aggregate, plus all timed repetitions, deployed bytes and cumulative process peak RSS.
- [Per-image R@1 counts](012a_groups.csv) contain 18,000 rows keyed by condition, seed and evaluation image ordinal.
- [Historical comparisons](012a_parity.csv), [control diagnostics](012a_controls.json), [decision and intervals](012a_screen.json), execution log (historical reference `012a_execution.log`) and test log (historical reference `012a_tests.log`) record the run and safeguards. Nine targeted tests passed.
- [Offline reproduction](../protocols/012a_reproduction.md) and SHA-256 manifest (historical reference `../manifests/012a_SHA256SUMS`) specify the commands and archived files.

This exploratory result is conditional on the previously evaluated COCO gallery and fixed source fits. It addresses the nominated 16-neighbor correction and coefficient under this protocol. The study did not sample new galleries, vary the encoders or assess downstream behavior.
