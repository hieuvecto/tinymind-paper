> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP015A · Shared latent subspace

**INCONCLUSIVE.** At the locked primary operating point (256 Flickr8k pairs, 32 dimensions), regularized CCA reached **11.03% Recall@1** on the reused COCO gallery versus **8.80%** for the locked PCA + Ridge baseline. The difference was **+2.23 percentage points**, paired 95% interval **[−0.17, +4.70] pp**. The point estimate cleared the +2 pp practical threshold, but the lower bound did not exceed zero and the upper bound did not fall below +2 pp. [Registered protocol](../protocols/015a_shared_latent_subspace.md) · [Decision data](015a_screen.json)

## Baseline selection and historical reference

The 3-fold, image-grouped validation used only the historical Flickr8k fit prefixes and retained all captions of any original image in one fold. At 256/32, mean validation R@1 was **27.99%** for M2 and **27.21%** for M1. M2 was selected on this basis before any COCO scoring. The three Ridge regularizers were 0.1, 0.1 and 1.0. CCA selected relative regularization 1.0 on all three seeds. The lock includes fold and ordered-pair fingerprints and every rank-feasible setting. The separate parity replay at 256/64 matched all **18** archived metric values exactly at tolerance 1e-12. Its mean R@1 was **12.20%** (12.0%, 13.4%, 11.2%). That reference uses 64 dimensions. The primary comparison uses newly computed 32-dimensional results. [Selection](015a_selection.json) · [Validation trials](015a_validation.csv) · [Parity](015a_parity.csv)

| Training seed | PCA + Ridge R@1 | Regularized CCA R@1 | CCA minus Ridge |
| --- | ---: | ---: | ---: |
| 60611 | 7.40% | 11.60% | +4.20 pp |
| 60612 | 9.50% | 11.00% | +1.50 pp |
| 60613 | 9.50% | 10.50% | +1.00 pp |
| Fixed-seed mean | 8.80% | 11.03% | +2.23 pp |

The paired bootstrap used 5,000 draws of 200 original image identities. The five caption queries of each image stayed together. Within each image, the paired seed effects were averaged before resampling. The fixed gallery stayed intact. [Group counts](015a_primary_groups.csv)

## Primary operating point and controls

| Method | R@1 | R@5 | R@10 | MRR | mAP | Parameters | Fitted bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 PCA + scaled Procrustes | 9.37% | 26.73% | 37.70% | .1863 | .1862 | 26,369 | 210,952 |
| M2 PCA + Ridge | 8.80% | 28.13% | 38.57% | .1871 | .1870 | 26,368 | 210,944 |
| M3 Regularized CCA | 11.03% | 31.67% | 42.53% | .2139 | .2134 | 25,344 | 202,752 |
| M4 PLS-SVD | 13.40% | 36.87% | 48.67% | .2480 | .2478 | 25,344 | 202,752 |
| M5 Random projection + Ridge | 3.20% | 8.27% | 12.83% | .0727 | .0722 | 26,368 | 210,944 |
| M6 Shuffled CCA | 0.33% | 1.90% | 4.03% | .0254 | .0254 | 25,344 | 202,752 |

M6 did not trigger the registered diagnostic. Its mean was 0.33% against analytic uniform-rank chance of 0.501%. Its paired difference from M3 was −10.70 pp [−13.20, −8.33]. Its difference from analytic chance was −0.17 pp [−0.40, +0.13]. The three derangements were bijections with zero fixed points. M5 retains supervised pairing through Ridge and only randomizes compression. M4's higher point estimate at the primary operating point is secondary. M1 was also descriptively above the locked M2 on COCO. Neither observation changes the prespecified comparison.

The deployed CCA arrays include both means and the two projections with whitening fused into them. CCA used 8,192 fewer fitted bytes than Ridge here. The primary CCA views each had numerical rank 255 for every seed. Their regularized retained-axis condition numbers ranged 27.29–31.27 for text and 17.96–19.21 for vision. The condition-level CSV records ranks, conditioning, paired singular values, storage components and timing. [Metrics](015a_metrics.csv)

## Secondary sweeps

Reported numbers are exploratory fixed-seed means in Recall@1 percent. Comparisons across these cells are descriptive and have no multiplicity adjustment. The best observed CCA mean on this grid was 18.80% (800/32). The highest method/cell mean was 22.30% with PLS-SVD (800/128).

| Pairs | Dimensions | M1 | M2 | M3 | M4 | M5 | M6 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 8 | 3.37 | 4.60 | 6.67 | 7.93 | 0.63 | 0.60 |
| 256 | 16 | 6.10 | 6.37 | 10.10 | 11.83 | 1.13 | 0.33 |
| 256 | 32 | 9.37 | 8.80 | 11.03 | 13.40 | 3.20 | 0.33 |
| 256 | 64 | 12.20 | 11.50 | 10.83 | 14.23 | 4.10 | 0.23 |
| 256 | 128 | 12.87 | 11.30 | 8.77 | 12.90 | 6.60 | 0.60 |
| 64 | 32 | 5.23 | 5.63 | 5.00 | 6.87 | 1.37 | 0.50 |
| 128 | 32 | 8.07 | 8.00 | 8.10 | 10.50 | 1.30 | 0.13 |
| 800 | 32 | 12.00 | 10.17 | 18.80 | 19.30 | 3.73 | 0.70 |

There are 306 scored method/seed rows across 17 feasible cells, plus 2,142 source validation fold rows. The 54 skipped method/seed rows are the three cells 64/64, 64/128 and 128/128. They violate the centered rank bound in at least one grouped validation training fold. No evaluated condition failed. Dimension sweep (historical reference `015a_dimensions.png`) · Pair budget sweep (historical reference `015a_data_efficiency.png`) · [Skips](015a_skipped.csv)

## Runtime and reproducibility

The measured command took 60.76 s wall and 59.51 s user CPU time on an AMD EPYC 9V74 with one linear algebra thread. The experiment's measured high-water process RSS was 397,992 KiB (388.7 MiB), including cache validation and library imports. Source validation took 33.63 s and candidate evaluation took 21.80 s. Mean primary fit / projection / scoring seconds were 0.0396 / 0.0015 / 0.0097 for M2 and 0.0508 / 0.0014 / 0.0170 for M3. These are single-run timings, not an efficiency benchmark. No encoders ran and no new embeddings were computed.

The repository started at `revision-withheld`. Protocol commit `revision-withheld` preceded implementation and tests at `revision-withheld`, the execution commit. The standalone results commit follows those two commits. The first test command did not find an uncreated sparse-checkout test directory. Creating it allowed all 13 tests to pass. The initial execution wrapper lacked `/usr/bin/time` and never invoked the experiment. Shell timing then recorded the successful complete run. [Reproduction](../protocols/015a_reproduction.md) · [Runtime and versions](015a_environment.json) · Cache fingerprints (historical reference `015a_inputs.json`) · Execution log (historical reference `../logs/015a_execution.log`)

The benchmark reuses previously evaluated Flickr8k and COCO cohorts and the historical encoder pairing. The interval does not include variability from new galleries, seeds, encoders or domains. Validation matching on Flickr8k need not select the strongest COCO mapping. Near-duplicate and encoder pretraining exposure limitations in EXP008A still apply. Retrieval outcomes here provide no direct evidence of functional knowledge transfer or distillation.
