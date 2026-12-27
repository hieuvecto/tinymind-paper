# Methods, outcomes and evidence scope

The source pool uses Flickr8k caption-zero pairs and frozen MiniLM text features. Image views use MobileNetV3-Small or DINOv2-Small. Most maps are centered 32-dimensional PLS-SVD with cosine ranking, with Ridge where specified. Source-only fits exclude the gallery. Caption withholding simulates scarce labels within an existing pool. Reuse of the same COCO development gallery and fixed negatives, paired sets of five captions per owner, overlapping source orders and nested 100, 200 and 400 pair prefixes qualify all intervals. Later questions were chosen using prior results.

## Registered comparisons

Primary intervals below use 95% coverage and effects use pp. The JSON preserves full precision and separates registered controls from descriptive rows.

| Study | Design and primary contrast | Effect and outcome |
| --- | --- | --- |
| EXP021A | S3200 vs D800 uses 800 paired captions with more teacher targets for S3200. Three fixed draws contribute to the score. | +0.7467 [0.0000, +1.4933]. Pipeline and attribution both inconclusive under the recorded exploratory exception. |
| EXP021B | Image targets S vs caption targets C at fixed DINO-derived basis and Ridge penalty, 800 pairs. | +0.3000 [−0.5000, +1.0800]. Direction unresolved. +1 pp is descriptive. |
| EXP021C | Caption-target C-DINO vs C-Mobile changes the companion image view for the query basis, at 800 pairs. | −0.2800 [−0.7400, +0.1800]. Direction unresolved. |
| EXP022A | S vs C-Mobile at matched low budgets. S changes teacher exposure as caption budget changes. | +0.1371 [−0.0652, +0.3458]. Below +1, direction unresolved. The 800-pair results are descriptive. |
| EXP023A | One fixed, image-only coverage selector at 100 captions vs 32 uniform Random-100 fits. | −0.07375 [−0.54939, +0.44688]. Direction unresolved. Random-200 is descriptive. |
| EXP024A | Direct DINO vs Direct MobileNet across the three budgets at 32 dimensions. | +2.7404 [+2.1062, +3.3815]. Clears +2 under prospective amendment 1. DINO is required at gallery ingestion. |
| EXP025A | B−A tests 25% smoothing from five DINO neighbors against unchanged Mobile Direct. | +0.0235 [−0.0375, +0.0835]. Below +1, direction and attribution unresolved. |
| EXP026A | MobileNet 64D vs 32D Direct. The 32D encoder gap recurs from EXP024A, with separate registered bootstrap streams. | +0.1321 [−0.0152, +0.2798]. Below +0.5, direction unresolved. Narrowing is 32D gap minus 64D gap, −0.1365 [−0.3844, +0.1108], descriptive. |
| EXP027A | C (Expanded DINO Ridge) vs A (Mobile Direct), 100/200/400 pairs, training-only DINO. | +0.4496 [+0.1281, +0.7690]. Positive direction, below +1, gated attribution unresolved. |
| EXP028A | Earlier MobileNet expansion vs final expansion, with matched 32D fit. | −0.8192 [−1.1677, −0.4890]. Negative for this tested tap, below +0.5. It gives no early-exit timing evidence. |

EXP021A's historical parity gate failed for all seven ranking digests. D3200's first draw differed in MRR and mAP by about 2.41966705e-9 each against a 1e-12 tolerance. After parity diagnostics and before exploratory scoring, an owner exception permitted the recorded discrepancies without changing either decision. The pipeline passes if the point is at least +1 and the lower limit exceeds zero, and fails if the upper limit is below +1. Attribution passes if every 98.75% lower limit exceeds zero and fails if any upper limit is at or below zero. Otherwise the screen is inconclusive. The four controls are S800, Self, Shuffle and Student-only. Only Shuffle's adjusted interval excludes zero.

EXP024A's historical DINO recovery and compatibility checks failed. Amendment 1 held the threshold and schedule fixed and used a prospective baseline with a recorded 64/64 repeatability sample. This sample establishes neither historical equivalence nor full-array or cross-host repeatability. EXP028A's saved evidence includes two locks, four pooled arrays and a private ledger of 1,800 ordered starts and completions. These record full-forward extraction. They cannot establish original feature computation beyond the available records.

For the other studies, strict signs compare interval limits with zero. For interval-based utility rules, a lower limit above the margin supports priority, an upper limit below it falls short and equality is unresolved. EXP025A and EXP027A also require primary success and both adjusted 97.5% control lower limits above zero for attribution. EXP025A's B−C and B−D intervals span zero. For EXP027A, C−B is +0.5102 pp [+0.2892, +0.7369] and C−D is +0.4267 pp [+0.2065, +0.6560]. C−B changes Ridge alpha from n/800 to 1. D shares C's image exposure and penalty but uses predictions from B and inherits its teacher state. Cold teacher image encodings are 0/n/800/n for A/B/C/D. The actual run used a shared cache and zero encoder calls. The four image paths use MobileNet for ingestion and MiniLM for queries. These findings give no caption-saving factor, economic break-even or deployment-speed result.

## Resampling and dependence

- EXP021A resamples paired owner clusters with three fixed draws. EXP021B/C resample paired owner clusters with fixed fits. All five captions for each owner stay together.
- EXP022A and EXP024A–028A cross order and owner resamples, sharing indices across arms and budgets within each study and giving equal weight to the three nested budgets. EXP023A keeps the candidate fixed and crosses 32 reference orders and owners. It also has 32 archived precision proxies, 29 spanning zero. Proxies describe reference precision.
- The protocols use 10,000 replicates and linear percentile limits with study-specific PCG64 streams. Specific schedules, seeds and grouping keys are omitted. Experiment-specific adjustments do not provide a family-wide correction.
- EXP021A S800 recurs as EXP021B S and a descriptive EXP022A arm. EXP021B C recurs as EXP021C C-DINO. EXP021C C-Mobile recurs at the descriptive EXP022A endpoint. EXP023A reuses EXP022A random references. The six-file census likewise includes recurring Mobile Direct, DINO Direct and teacher records across later comparisons. Neither rows nor digests count independent trials.
- The historical findings and aggregate arithmetic are archived. The grouped replays, original execution and external replication have separate evidence requirements. The report's sampled comparisons cannot establish causal mechanism, irreversible encoder loss, domain transport or broad performance guarantees.

Original explanatory prose by Hieu Phuoc Truong, TinyMind Research, is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party material and evidence files are outside this grant. [License scope](LICENSING.md)
