> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP017A · Does direct MobileNetV3-Large improve retrieval on unseen images?

**INCONCLUSIVE at the registered +2 percentage point threshold.** Large retrieved more correct images than Small in every fixed training draw. Its mean gain was **+1.41 pp** (paired 95% CI **+0.44 to +2.39**). The estimate fell short of the required gain, while the upper bound still allows it. The interval excludes zero under this conditional analysis. This is neither a pass nor evidence of equivalence.

| Draw | Small R@1 | Large R@1 | Matched DINOv2-S R@1 | Large − Small (pp) | Large − DINO (pp) | Small − DINO (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 61601 | 6.06% | 7.38% | 12.20% | +1.32 | −4.82 | −6.14 |
| 61602 | 6.40% | 8.16% | 12.26% | +1.76 | −4.10 | −5.86 |
| 61603 | 6.20% | 7.36% | 12.48% | +1.16 | −5.12 | −6.28 |
| Mean | 6.22% | 7.63% | 12.31% | +1.41 | −4.68 | −6.09 |

Both secondary contrasts favored matched DINOv2-Small. The paired intervals were [−6.00, −3.35] pp for Large minus DINO and [−7.53, −4.70] pp for Small minus DINO. All contrasts use the same 10,000 PCG64(61702) resamples of 1,000 original images. Each image contributes one paired difference averaged over five captions and three fixed fits. Percentiles use linear interpolation. See [full metrics](017a_metrics.csv), [image counts](017a_groups.csv) and [unrounded contrasts](017a_screen.json).

Recall and JPEG ingestion (historical reference `017a_retrieval.png`)

## CPU costs

| Direct encoder | Median ms | p95 ms | Deployed image bytes per fit | All three fits (s) | Gallery encoding (s) |
|---|---:|---:|---:|---:|---:|
| Small | 11.49 | 14.63 | 3,908,986 | 2.03 | 12.79 |
| Large | 18.68 | 23.99 | 12,239,386 | 3.60 | 19.42 |
| DINOv2-Small | 165.79 | 203.82 | 88,328,116 | 0.97 | 175.71 |

Large used more bytes and took longer per image than Small. Both MobileNets had lower local ingestion latency than the stronger DINO reference. Each [timing](017a_timings.csv) spans reading a local JPEG through the normalized direct projection. The 60 shared images × three heads × three encoders yielded 540 observations, with balanced execution positions after warmup. Every timed output matched its projected gallery vector within 1e-10. [Deployment sums](017a_fits.csv) count backbone state, preprocessing metadata and one image mean and projection. They exclude runtime, index, text encoder and text projection. The measurement excludes model startup, networking and retrieval. Host load and file caching can affect latency.

Selection inspected 167,089,724 JPEG bytes in 87.15 s including metadata checks and acquisition. The [offline run](017a_environment.json) took 341.89 s wall and 340.48 CPU seconds on one pinned CPU, peaking at 1,275,736 KiB RSS. MiniLM setup and encoding took 32.60 s. Historical cached features reduce offline work. These times exclude their original creation. Per-draw scoring times are in the metrics table.

## Evidence and scope

The study followed EXP016D, where an observation on a reused gallery motivated a new hypothesis. EXP016A–D evaluated Ridge distillation and its constraints. This closes that line for v1.1 and evaluates direct alignment only. Gallery size changes retrieval difficulty, so no historical recall is used as a quantitative comparator.

The [protocol](../protocols/017a_independent_direct.md) at `revision-withheld` preceded [implementation](../experiments/017a_independent_direct.py) at `revision-withheld` and frozen selection (historical reference `../manifests/017a_selection.json`) at `revision-withheld`. The run records this exact ledger revision. The base was main `revision-withheld`.

- Historical coverage included EXP006A's 1,100 Flickr8k images, all 4,952 EXP016C additions across budgets, 456 each from EXP008A and EXP011A, and 1,000 from EXP015B. EXP009A quadrants map back to EXP008A. Follow-on uses of these galleries are covered. The checks included 7,964 source photo identities and decoded pixel hashes, 9,564 COCO annotation IDs and 39,803 distinct normalized caption keys.
- Official COCO val2017 contained 5,000 images. Historical image or photo matches excluded 1,401, and caption matches excluded another 151. Of 3,448 metadata-eligible IDs, PCG64(61701) proposed 1,008. Eight shared normalized captions with previously accepted images. No fetch failures or RGB collisions occurred. All five historical intersections were empty. We checked 5,005 eligible annotations on selected images, scoring the first five per image in annotation ID order. No normalized caption crossed image boundaries. The ledger (historical reference `../manifests/017a_index.json`) uses SHA-256 of UTF-8 `017a:kind:integer` for image, photo and annotation identifiers.
- Each fit used the same 800-image prefix and the first 2,400 additions for its archived draw. MiniLM caption ordinal zero and frozen image features were centered on Flickr8k only. We used the two 32D PLS-SVD projections, cosine ranking and stable gallery order. DINOv2-Small received the same 3,200 pairs as both MobileNets. No historical teacher outputs entered the fits.
- Independent here refers to evaluation identities within COCO. Exact matching cannot detect all crops, near-duplicates, paraphrases or pretraining exposure. The interval conditions on fixed fits and gallery negatives. It omits variation from retraining or changing the gallery. This internal evaluation cannot establish causal effects of model capacity, successful distillation, or model interchangeability.

## Validation and operational notes

The first invocation failed at output directory creation because a scratch shell file occupied that path. The file was renamed before any input load, encoding or scoring. The frozen commit and methods stayed unchanged. The subsequent offline run matched [all 36 historical metrics](017a_parity.csv) exactly, including six complete ranking hashes and 1,200 grouped counts, before new scoring. All nine conditions completed once. No conditions were dropped.

Five targeted tests passed. A separate numerical verifier (historical reference `../scripts/017a_archive.py`) reconciled 9,000 counts and all paired intervals and checked the timing schedule, deployment sums and summary values. This is internal verification. See verification log (historical reference `../logs/017a_verify.log`), provenance (historical reference `017a_inputs.json`), [reproduction commands](../protocols/017a_reproduction.md) and checksums (historical reference `../manifests/017a_SHA256SUMS`). No unresolved execution blocker remains. Full replay requires authorized private assets.
