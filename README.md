# TinyMind v1.2 · Frozen cross-modal retrieval evidence

The v1.2 series asks when additional teacher targets help frozen text-to-image retrieval under scarce caption supervision. It covers ten studies using Flickr8k source captions and a reused 1,000-image COCO development gallery. Each gallery owner has five query captions. The outcome is exact-owner Recall@1.

## Offline check

```sh
python3 -IB replay.py
```

Tested on Linux x86_64 with CPython 3.12.14 and its standard library. The command checks the exact file set and SHA-256 manifest, recomputes the ten primary point estimates from aggregate hit totals, then evaluates registered gates using archived interval endpoints. Unrounded point comparisons use an absolute tolerance of 1e-12 percentage points (pp). Decisions use the full recorded endpoints and the original strict or inclusive inequalities. The same command works from a plain export, a normal Git clone or a Git archive extraction. A standard root Git metadata directory is excluded from the payload inventory. Other directories, unexpected hidden files and symlinks are rejected. No installation, external input or model execution is needed.

| Tier | Coverage |
| --- | ---: |
| Historical outcomes documented | 10/10 |
| Primary point estimates recomputed | 10/10 |
| Primary and applicable control gates checked with archived bounds | 10/10 |
| Interval records supplied as archived summaries | 73/73 |
| Interval endpoints recalculated from saved bootstrap distributions | 0/73 |
| Interval distributions regenerated from grouped observations | 0/73 |
| EXP023A precision proxies regenerated | 0/32 |
| Decisions fully replayed with independently regenerated intervals | 0/10 |
| Original inference reproduced | 0/10 |

The reviewed records supply archived endpoints, selected digests and summary diagnostics. They do not supply reusable bootstrap distributions or exact frequency histograms. Percentile recalculation would read a saved distribution. Bootstrap regeneration would use original paired observations and schedules, which are withheld. Full inference would require the original assets and rerunning feature extraction and retrieval. Archived interval checks and checksums do not establish full decision replay. Available summaries support arithmetic on saved results, without recovering per-image outcomes, rankings, features or conditions of original execution. A private audit previously matched the ten studies from authorized archives. That scope does not establish public replay or independent external replication.

## Main result and limits

EXP027A is the retrospective lead case. Expanded DINO Ridge (C) attained 3.3685% Recall@1, against 2.9190% for Mobile Direct (A). C−A is +0.4496 pp with a 95% interval [+0.1281, +0.7690]. Direction is conditionally positive and the entire interval is below the registered +1 pp threshold. Both adjusted 97.5% controls are positive. C−B also changes the Ridge penalty, and Self (D) inherits teacher information. The registered added-target attribution remains unresolved. EXP024A's direct encoder comparison clears +2 pp under the prospective baseline and requires DINO at gallery ingestion.

Use [Methods and outcomes](METHODS.md) for all ten study questions and gates, [the evidence matrix](evidence.json) for unrounded comparisons, [coverage](coverage.csv) for tiers and [inputs](INPUTS.md) for exclusions. The 1,920 low-budget comparison rows represent 1,248 distinct ranking digests and 672 repeats. These counts describe stored evidence. Shared outcomes, nested prefixes, common negatives, repeated gallery use and sequential study choices limit inference.

## Citation and coexistence

Cite TinyMind v1.2 using the title and author in [CITATION.cff](CITATION.cff), the relevant experiment IDs and the SHA-256 of this package's SHA256SUMS. The citation record has no assigned DOI. The published v1.1 report and its public replay concern earlier studies. Use the v1.2 branch root for this package and the main branch for v1.1. Its verifier recursively inventories files and checks a pinned digest, so a v1.2 subdirectory on main would invalidate v1.1 replay. [TinyMind v1.1](https://doi.org/10.5281/zenodo.25630292)

[License and attribution scope](LICENSING.md)

Original explanatory prose by Hieu Phuoc Truong, TinyMind Research, is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party material and evidence files are outside this grant. [License scope](LICENSING.md)
