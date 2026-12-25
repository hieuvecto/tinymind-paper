**EXP018F is historical INCONCLUSIVE and unavailable for public numerical replay.** The image counts and timing observations are withheld pending redistribution clarification. The independently generated schedule records the plan alone.

> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP018F · Does fixed token pooling preserve retrieval outside COCO?

**Overall INCONCLUSIVE.** On this custom Flickr30k gallery the full model retrieved the right image first on 17.16% of queries, compared with 15.71% after pooling. The estimated loss of 1.45 percentage points exceeded the allowed one-point margin. The interval includes losses on both sides of that margin, so **quality is INCONCLUSIVE**. The two earlier COCO quality passes did not replicate here.

Recall differences and five paired ingestion rounds (historical reference `018f_quality_timing.png`)

## What changed

Only the evaluation identities, captions and sampling seeds changed from [EXP018E](018e_report.md). The [registration](../protocols/018f_flickr30k_holdout.md) locked the methods before selection. The source ledger (historical reference `../manifests/018f_selection.json`) records full SHA-256 checks of the 4,390,240,817-byte ZIP and matching CSV from [nlphuji/flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k/tree/2b239befc81b6e3f035ce6bd52f5f4d60f5625f7), a mirror of the collection described by [Young et al. (2014)](https://aclanthology.org/Q14-1006/). We used numeric Flickr photo IDs from JPEG filenames, matching ZIP members and five original raw captions in source order. Sentence IDs were scoped to their corpus. Source access establishes no redistribution permission. Images, captions and model files remain private.

We checked all 8,000 pinned Flickr8k JPEGs, including the previous 6,052 images, and reconstructed exclusion sets through EXP018E covering 3,912 COCO images. The historical pool contained 11,912 photo IDs, 11,911 distinct decoded RGB hashes (7,999 within Flickr8k), 59,573 namespaced annotations and 59,277 normalized caption keys. Of 31,014 Flickr30k rows, 7,395 matched historical photo IDs and nine more matched historical captions. PCG64(61861) permuted 23,610 eligible IDs. One of the first 1,001 proposals shared a caption with an earlier acceptance. No proposal was rejected for an RGB collision. All four historical intersections were empty. The frozen index (historical reference `../manifests/018f_index.json`) includes 931 train, 39 validation and 30 test photos, all used solely for evaluation. The 5,000 queries had 4,998 distinct normalized keys. Repeated keys occurred only within the same image.

This custom mix is not a standard Flickr30k test score. Exact matches cannot detect all related photos, paraphrases or pretraining exposure. Both Flickr8k and Flickr30k draw from Flickr. The extensive overlap before exclusions and the filtering itself limit representativeness.

## Locked method and historical parity

Frozen DINOv2-Small and MiniLM supplied the original Flickr8k inputs for six separate 32D direct PLS-SVD heads, each fitted on 3,200 image and caption-zero pairs. No Flickr30k examples entered fitting, calibration or tuning. We rebuilt the EXP018E gallery features from local JPEGs and captions. All six training and ranking hashes, 6,000 image-level counts and all reference metrics matched exactly before new scoring ([parity](018f_parity.json), fingerprints (historical reference `018f_inputs.json`)).

The runner calls the original [EXP018E](../experiments/018e_holdout_replication.py) extraction, scoring and timing routines. New probes (historical reference `018f_new_traces.json`) and historical probes (historical reference `018f_historical_traces.json`) check the 16×16 raster, all 12 blocks, native and standalone parity and final normalization. Both paths keep 257 tokens through block 3. The reduced path averages 64 horizontal checkerboard pairs, preserving CLS and passing exactly 193 tokens into blocks 4–12. The full path retains 257. No alternative merging rule was evaluated.

## Retrieval

| Draw | Full R@1 | 75% R@1 | Change (pp) |
|---|---:|---:|---:|
| 61601 | 17.18% | 15.68% | −1.50 |
| 61602 | 17.46% | 16.12% | −1.34 |
| 61603 | 16.84% | 15.34% | −1.50 |

Across the fixed fits, top-one hits fell from 2,574 to 2,357. The withheld image counts show fewer hits on 267 images, more on 187 and unchanged totals on 546. [Per-draw metrics](018f_metrics.csv) also show lower R@5, R@10 and MRR in every draw. With one relevant image per query, mAP equals MRR.

| Gallery | Full R@1 | 75% R@1 | Change (pp) | Paired 95% CI (pp) | Quality |
|---|---:|---:|---:|---:|---|
| [EXP018B COCO](018b_metrics.csv) | 12.313% | 12.153% | −0.160 | [−0.967, +0.660] | PASS |
| [EXP018E COCO](018e_metrics.csv) | 11.367% | 11.340% | −0.027 | [−0.707, +0.673] | PASS |
| EXP018F Flickr30k | 17.160% | 15.713% | −1.447 | [−2.260, −0.620] | INCONCLUSIVE |

The Flickr30k paired interval excludes zero but crosses −1 pp. Its lower endpoint does not establish noninferiority and its upper endpoint does not establish a loss beyond the margin. PCG64(61862) resampled 1,000 image clusters 10,000 times, keeping all five captions and three fixed draws together. The gallery remained fixed. Comparisons across galleries are descriptive. Lower full recall on COCO leaves fewer correct queries to lose, so an absolute margin may be easier to satisfy near the floor. All full recalls were above the 0.1% uniform chance level. Different captions, distractors and source overlap preclude attributing the gap to a floor effect alone.

## Cost PASS

The [schedule](../manifests/018f_schedule.json) fixed 60 gallery images and five balanced rounds with three heads. After warming both paths, each round contained 180 calls per path. The withheld raw timings retain all 1,800 calls. Latencies below are milliseconds. Ratios use unrounded medians.

| Round | Full p50 | Full p95 | 75% p50 | 75% p95 | Full / 75% |
|---|---:|---:|---:|---:|---:|
| 1 | 177.51 | 222.15 | 144.52 | 185.11 | 1.22832× |
| 2 | 165.95 | 187.21 | 137.53 | 162.79 | 1.20666× |
| 3 | 169.98 | 204.34 | 139.63 | 169.77 | 1.21735× |
| 4 | 183.53 | 226.71 | 148.18 | 183.31 | 1.23853× |
| 5 | 173.21 | 209.22 | 142.37 | 171.33 | 1.21660× |
| Pooled | 173.15 | 218.17 | 141.60 | 175.78 | **1.22278×** |

All five rounds reached the 1.20× threshold. The [decision](018f_screen.json) uses the pooled ratio. The exploratory 95% interval was **[1.21220, 1.22955]×**, resampling 60 paired images 10,000 times with PCG64(61864), retaining all rounds and fits for each image. The range across rounds was wider than this conditional interval. Round 2 cleared the threshold by just 0.00666×. An image bootstrap cannot capture other host or load conditions. The archived median ratios were [1.20558× in EXP018B](018b_screen.json) and [1.21361× in EXP018E](018e_screen.json). Timing samples and workloads differ across studies.

Timing included local JPEG loading, preprocessing, batch-one standalone inference including merging, centered projection and normalization. There were no hooks or feature caches inside timing. The largest absolute projection discrepancy measured outside the timer was 6.67×10⁻¹⁶ or less. Search and text encoding were outside the measurement. The same weights and all 12 blocks remain necessary.

## Execution evidence

Source verification and selection (historical reference `../logs/018f_selection.log`) took 336.56 s. The offline run (historical reference `../logs/018f_execution.log`) used one thread on CPU 0 of an AMD EPYC 9V74. [Resource records](018f_environment.json) show 951.99 s wall time, 950.61 s CPU, 837,172 KiB peak RSS and 296.92 s for the warmed benchmark including warmup. No conditions or rounds were dropped. See six tests (historical reference `../logs/018f_tests.log`), separate arithmetic checks (historical reference `../logs/018f_verify.log`), checksums (historical reference `../manifests/018f_SHA256SUMS`) and [reproduction instructions](../protocols/018f_reproduction.md). All verification was internal.
