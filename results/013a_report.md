> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP013A · Collective alignment with a training-only CLIP image view

**FAIL.** At 256 Flickr8k fit pairs and 32 dimensions, collective alignment reached **13.57% Recall@1** on the reused COCO gallery, versus **13.40%** for exact EXP015A M4 PLS-SVD. The gain was **+0.17 percentage points**, paired 95% interval **[−1.13, +1.47] pp**. Its upper bound was below the registered +2 pp practical threshold. [Protocol](../protocols/013a_collective_alignment.md) · [Decision](013a_screen.json)

## Primary comparison and attribution

| Flickr8k seed | M4 R@1 | Collective R@1 | Difference (pp) | Shuffled Z R@1 |
| ---: | ---: | ---: | ---: | ---: |
| 60611 | 12.70% | 13.20% | +0.50 | 12.10% |
| 60612 | 13.00% | 12.90% | −0.10 | 12.40% |
| 60613 | 14.50% | 14.60% | +0.10 | 12.80% |
| Fixed-seed mean | 13.40% | 13.57% | +0.17 | 12.43% |

Mean collective minus shuffled Z was **+1.13 pp [−0.60, +2.93]**. The positive lower-bound requirement for correctly paired Z was unmet. This control retains correct MiniLM–DINOv2 pairing and shuffles only the auxiliary view. The 800-pair single full-source condition yielded **18.70%** for collective, **19.30%** for M4, and **13.50%** for shuffled Z. All full-set order checks passed. The 800-pair permutations use the same fit set and count only as consistency checks.

| Primary method | R@1 | R@5 | R@10 | MRR | mAP | Mean first-hit median | Inference fitted bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4 | 13.40% | 36.87% | 48.67% | 0.2480 | 0.2478 | 11.33 | 202,752 |
| Two-view eigensolve | 13.40% | 36.87% | 48.67% | 0.2480 | 0.2478 | 11.33 | 202,752 |
| Collective | 13.57% | 37.47% | 50.10% | 0.2530 | 0.2528 | 10.67 | 202,752 |
| Shuffled Z | 12.43% | 33.20% | 44.03% | 0.2290 | 0.2287 | 14.33 | 202,752 |

Intervals use 10,000 common paired draws over 200 original COCO images. All five caption outcomes stay together within an image. The paired difference is averaged across the fixed source seeds within each image. These intervals condition on the reused gallery and existing fits. [Condition rows](013a_metrics.csv) · [Grouped counts](013a_groups.csv)

## Parity and inference checks

All **36** archived M4 endpoints at 256/32 and 800/32 matched exactly. The two-view eigensolve matched the M4 rankings for every query (maximum cosine difference **2.43 × 10⁻¹⁴**, below 1e-12). Full-set order checks had zero rank differences. Deleting Z by reloading only four X/Y arrays preserved every rank and cosine value exactly. Each shuffled Z fit verified a bijection with zero fixed points. Only authorized source and target arrays were opened. CLIP text, target CLIP and EXP015B inputs were outside the run. No encoder ran. [Parity](013a_parity.csv) · [Controls](013a_controls.json) · Input hashes (historical reference `013a_inputs.json`)

## Resources, scope and limitations

One offline CPU run on AMD EPYC 9V74 took **3.24 s** wall, **3.85 CPU s** and **172,032 KiB (168.0 MiB)** peak process RSS, including cache and evaluation. Cache verification took 0.077 s. At 256 pairs, mean fit time was **0.1270 s** collective versus **0.0469 s** M4. Mean projection and retrieval times were **0.0015 / 0.0091 s** collective and **0.0017 / 0.0097 s** M4. These are pipeline timings from one run. Collective fitting retained **337,920 bytes** including the auxiliary mean and block, excluding temporary solver workspace. Inference retained **202,752 bytes** for both methods. The auxiliary view uses CLIP features learned through additional multimodal pretraining.

The gallery was already used in EXP008A and EXP015A. The result is exploratory and depends on the fixed gallery, selected source pairs and historical encoders. Near-duplicates and encoder pretraining exposure remain unknown. The run measured zero-shot retrieval and does not provide downstream evidence of functional transfer. EXP015A INCONCLUSIVE and EXP015B PASS remain frozen.

Starting revision `revision-withheld`. Registered protocol `revision-withheld` preceded implementation `revision-withheld`. All 11 targeted tests passed. Twenty-four score rows and 2,400 grouped count rows were preserved. No execution blockers remained. [Reproduction](../protocols/013a_reproduction.md) · [Environment](013a_environment.json) · Integrity (historical reference `../manifests/013a_SHA256SUMS`)
