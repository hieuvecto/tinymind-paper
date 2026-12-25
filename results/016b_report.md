> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP016B · Final-stage MobileNet tuning and retrieval bottlenecks

## Primary decision

**FAIL.** With 800 student pairs, tuning the final MobileNet features block raised mean R@1 from **10.433% to 10.467%** relative to the frozen backbone with the same GELU head. The difference was **+0.033 percentage points** (paired 95% CI **[−0.200, +0.267] pp**). The upper bound fell below the preregistered +2 pp threshold.

| Optimization seed | Frozen GELU R@1 | Tuned GELU R@1 | Difference |
| --- | ---: | ---: | ---: |
| 162011 | 9.90% | 10.10% | +0.20 pp |
| 162012 | 10.80% | 10.60% | −0.20 pp |
| 162013 | 10.60% | 10.70% | +0.10 pp |

All uncertainty intervals resample original COCO image identities. Five captions stay together, and the three paired seed differences are averaged within each cluster. The 95% percentile intervals use 10,000 draws with seed 162031. They condition on the reused gallery and fixed fits.

## Head design, final-block tuning and student exposure

| Student pairs | Frozen linear | Frozen GELU | Tuned linear | Tuned GELU |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 6.70% | 6.97% | 7.00% | 7.00% |
| 400 | 8.60% | 9.23% | 8.67% | 9.17% |
| 800 | 10.27% | 10.43% | 10.20% | 10.47% |

| Student pairs | Tuning with GELU | Tuning with linear head | GELU effect, frozen | GELU effect, tuned | Interaction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | +0.03 pp | +0.30 pp | +0.27 pp | +0.00 pp | −0.27 pp |
| 400 | −0.07 pp | +0.07 pp | +0.63 pp | +0.50 pp | −0.13 pp |
| 800 | +0.03 pp | −0.07 pp | +0.17 pp | +0.27 pp | +0.10 pp |

Every arm gained at least 3.20 pp in mean R@1 from 200 to 800 pairs. Under the 800-pair fixed schedule, GELU effects and the head–tuning interaction were small, with intervals that included zero. The modest descriptive GELU gain at 400 pairs did not persist at that size of effect at 800. The budget figure (historical reference `016b_budget.png`) shows the observed range across optimization seeds. The [decision record](016b_screen.json) contains paired intervals, per-seed effects, and all budget contrasts.

Student exposure was the largest observed factor under this schedule. The teacher used all 800 pairs for every arm and budget, while every student had 10,240 pair presentations. This design measures the effect of the number of distinct student pairs under equal updates and a full-data teacher. Final-block tuning reduced average training loss in the last 20 updates at 800 pairs for all three GELU seeds (frozen range 0.346–0.354, tuned range 0.328–0.335), with little change in held-out R@1. These findings apply to the tested last block and optimizer schedule. They do not establish a general MobileNet capacity bottleneck.

## Supervision controls and teacher-quality gate

The historical EXP016A teacher T, Ridge student S and direct MobileNet D reproduced their six retrieval metrics and 200 R@1 image counts per arm exactly. Their R@1 values were 19.30%, 11.50% and 10.50%, respectively.

| 800-pair comparison with tuned GELU | Reference R@1 | Tuned minus reference | Paired 95% CI |
| --- | ---: | ---: | ---: |
| Historical DINOv2 T | 19.30% | −8.83 pp | [−12.90, −4.90] pp |
| Historical MobileNet Ridge S | 11.50% | −1.03 pp | [−2.90, +0.73] pp |
| Historical direct MobileNet D | 10.50% | −0.03 pp | [−2.63, +2.60] pp |
| Matched teacher-text targets | 8.97% | +1.50 pp | [−0.57, +3.63] pp |
| Matched deranged image targets | 0.40% | +10.07 pp | [+7.27, +13.13] pp |

**Quality vs DINOv2 FAIL.** The upper confidence bound for the tuned GELU student fell below the registered −2 pp noninferiority margin. The shuffled control shows that pairing the target with the source image mattered. The matched teacher-text comparison did not clear the positive lower-bound requirement, so the screen did not establish a benefit specific to the teacher's image targets. The teacher-text target shares the full teacher basis. The historically direct arm uses its own text projection.

## Protocol and fidelity

The start revision was `revision-withheld`. The [preregistration](../protocols/016b_mobilenet_final_stage.md) at `revision-withheld` preceded the implementation commit `revision-withheld` and all new scoring. The controller verified original sample order, manifests, checkpoint hashes, and every JPEG and decoded RGB fingerprint. No COCO fit or selection was performed.

Each of the 42 fits used exactly 320 updates. The heads had 77,984 parameters each and used identical seed-matched initial weights, source order and batches. Earlier weights and all BN running buffers remained fixed. The paired fit audit records seed-matched fingerprints, changed parameter names and fit timings. All 1,000 frozen split-path feature outputs agreed exactly with independent raw-image forwards. Private cached prefix activations occupied 15,052,800 source bytes and 3,763,200 gallery bytes. There were no skipped fits or input replacements.

The first execution completed fitting and evaluation but stopped during isolated deployment validation. The worker transmitted float32 vectors as JSON numbers. Default decoding into float64 changed the dtype used for normalization and changed some gallery ranks. A diagnostic replay with the same fitted checkpoint showed that explicitly restoring float32 recovered the exact archived ranking fingerprint. The transport fix at `revision-withheld` changed only decoding in the deployment verifier and added a regression test. The registered design, training and scoring methods stayed fixed. The first failure, diagnostic result and replay parity are recorded separately.

## CPU image ingestion and deployment

**Efficiency PASS.** With seed 162011 fixed in advance, tuned MobileNet processed the same JPEGs **16.04× faster at the median**. Image-side deployment used **4.07 MB** versus **88.33 MB** for DINOv2. The student missed the quality gate against DINOv2. This exploratory comparison yields no replacement recommendation.

| Measurement | DINOv2 teacher | Tuned MobileNet, seed 162011 |
| --- | ---: | ---: |
| Median image latency | 167.39 ms | 10.44 ms |
| p95 image latency | 198.02 ms | 13.12 ms |
| Fresh-process model/processor/head load | 5.22 s | 2.40 s |
| Peak worker RSS | 524.8 MiB | 291.2 MiB |
| Full backbone tensor state | 88,226,304 B | 3,756,752 B |
| Image projection or head | 101,632 B | 311,936 B |
| Preprocessing metadata | 436 B | 170 B |
| Image deployment total | 88,328,372 B | 4,068,858 B |

The paired benchmark used one CPU core, batch one, a full warmup and three alternating passes over the same 200 local JPEGs. The 1,200 timings include decode, preprocessing, the entire frozen or tuned encoder, projection and normalization. Cold load was measured in fresh processes with uncontrolled OS cache. The figures exclude text encoding, shared text projection and cached search, which are separate costs. Offline supervision still requires the complete 800-pair teacher basis and image cache. The measured study took 287.98 s wall time, including 95.20 s for paired student fits. Controller CPU time was 123.08 s excluding workers, and controller peak RSS was 517.8 MiB.

The isolated worker rebuilt each seed's gallery directly from the verified JPEGs. All three complete ranking fingerprints matched the parent rankings exactly. Existing DINOv2 weights, DINOv2 activations, teacher gallery and stored prefix-activation probe were all inaccessible inside the worker. The isolated worker retained the full MobileNet backbone. Only the matched MiniLM scoring stayed outside it.

## Evidence and scope

- [Retrieval metrics](016b_metrics.csv), [per-image counts](016b_groups.csv), and [historical parity](016b_parity.csv) preserve the outcomes for all 42 fits and three historical reference arms.
- [Training audit](016b_training_audit.json), [update losses](016b_training_loss.csv), cache provenance (historical reference `016b_inputs.json`), [prefix checks](016b_prefix.json), and [replay parity](016b_replay_parity.json) document the fits and the correction. Retrieval metrics, losses and grouped counts matched the first execution byte for byte. All 42 fit fingerprints reconciled.
- [Raw image latencies](016b_image_timings.csv), [cost summary](016b_cost.json), [environment](016b_environment.json), final log (historical reference `../logs/016b_execution.log`), first attempt (historical reference `../logs/016b_execution_initial.log`), diagnostic (historical reference `../logs/016b_transport_diagnostic.log`), six passing tests (historical reference `../logs/016b_tests.log`), and numerical verification (historical reference `../logs/016b_verification.log`) preserve implementation and execution evidence.
- [Offline reproduction](../protocols/016b_reproduction.md) and SHA-256 checksums (historical reference `../manifests/016b_SHA256SUMS`) identify the artefacts and commands. The post-run verification independently recomputed all 20 paired summaries from grouped outcomes and verified the cost decisions.

No execution blocker remained after the transport repair. The findings cover one previously used cohort, one pretrained compact backbone and one fixed training schedule. They do not establish performance on a new gallery, functional transfer or end-to-end service acceleration.
