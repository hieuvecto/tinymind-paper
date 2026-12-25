> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP015B · Independent holdout for shared-subspace transfer

**PASS.** PLS-SVD achieved **9.16%** zero-shot COCO Recall@1 versus **4.98%** for matched PCA + scaled Procrustes. The paired difference was **+4.18 percentage points**, 95% interval **[+3.24, +5.14] pp**. The point estimate was at least +2 pp and the lower bound exceeded zero. This is the fixed 800-pair, 32-dimensional comparison. Secondary methods do not enter the decision. [Protocol](../protocols/015b_independent_shared_subspace.md) · [Decision](015b_screen.json)

## Provenance and commit ordering

Started from `revision-withheld` after the preceding change merged. Protocol `revision-withheld` preceded implementation and tests `revision-withheld`. Replayed both fixed historical methods, obtaining exact parity for all 36 archived EXP015A endpoints (maximum absolute difference 0.0; tolerance 1e-12). New ledger and exclusions were frozen at `revision-withheld` before new encoding and scoring. The result commit follows the freeze. EXP015A remains INCONCLUSIVE for its separate CCA hypothesis. [Historical replay](015b_parity.csv) · Frozen selection (historical reference `../manifests/015b_selection_manifest.json`)

The exact official COCO caption ZIP and both member hashes matched the EXP008A references. Selected the full 1,000-image quota from val2017 and froze 5,000 caption IDs. Checked Flickr8k's 1,100 historical selections and the 912 distinct historical COCO identities represented by EXP008A/EXP011A. EXP009A's four regions per image were verified against EXP008A's identity set. EXP009B and EXP010A reuse that cohort, as does EXP015A for its COCO evaluation. Rejections were 89 historical image or source photo identities, 21 historical caption IDs or normalized caption keys and 3 repeats of a normalized caption key among new accepted images. No historical photo ID, COCO image ID, decoded RGB hash or normalized caption overlap remained. No fallback quota was needed.

Used the verified EXP006A Flickr8k source cache and the same historical fit order for all three seeds. Encoded only the frozen target with pinned local DINOv2 and MiniLM models. Held-out assets did not enter fitting, hyperparameter choice or method selection. CLIP was omitted. The two optional learned comparators used their previously locked source regularizers from EXP015A. [Input checksums and provenance](../manifests/015b_FROZEN_SHA256SUMS) · Model output fingerprints (historical reference `../manifests/015b_cache_manifest.json`)

## Retrieval results

| Source seed | PLS-SVD R@1 | Procrustes R@1 | Difference (pp) |
| ---: | ---: | ---: | ---: |
| 60611 | 9.16% | 4.98% | +4.18 |
| 60612 | 9.16% | 4.98% | +4.18 |
| 60613 | 9.16% | 4.98% | +4.18 |

| Method | R@1 | R@5 | R@10 | MRR | mAP | First-hit median rank, seed mean | Fitted bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA + scaled Procrustes | 4.98% | 14.60% | 21.06% | 0.1035 | 0.1035 | 83.00 | 210,952 |
| PLS-SVD | 9.16% | 24.16% | 33.26% | 0.1703 | 0.1703 | 30.00 | 202,752 |
| PCA + Ridge | 5.05% | 14.34% | 21.59% | 0.1062 | 0.1062 | 77.00 | 210,944 |
| Regularized CCA | 8.28% | 22.44% | 31.30% | 0.1602 | 0.1602 | 32.00 | 202,752 |
| Shuffled PLS-SVD | 0.12% | 0.72% | 1.27% | 0.0085 | 0.0085 | 480.83 | 202,752 |

Averaged the five captions within each holdout image and the paired effect of the three source seeds within each image. Used 10,000 common bootstrap draws of 1,000 original image identities, preserving the fixed gallery and fits. The shuffled arm did not trigger the registered diagnostic. Shuffled PLS-SVD differed from paired PLS-SVD by -9.04 pp [-10.35, -7.78]. Its Recall@1 was 0.12% versus analytic uniform-rank chance 0.10%. [Metrics](015b_metrics.csv) · [Text-free image counts](015b_groups.csv) · Plot (historical reference `015b_recall.png`)

## Resources and limits

Selection used 83.92 s and downloaded 162,689,620 JPEG bytes; selection peak RSS was 566,244 KiB. CPU encoding took 150.49 s wall, 295.74 CPU s, with peak RSS 701,860 KiB. DINOv2 and MiniLM numerical arrays total 9,216,256 bytes. Scoring took 9.45 s wall, 9.57 CPU s and 510,064 KiB peak RSS. CPU was AMD EPYC 9V74 80-Core Processor. Encoding used two CPU threads and numerical scoring used one BLAS thread. No paid compute or GPU. Storage and fitted bytes exclude the immutable historical encoder weights. [Reproduction](../protocols/015b_reproduction.md) · [Hardware and versions](015b_environment.json) · Execution logs (historical reference `../logs/015b_score.log`)

The holdout is independent of previous TinyMind evaluation selections by the recorded exact-match rules. Unknown semantic or visual near-duplicates and encoder pretraining exposure remain possible. All three primary seeds use the same 800 source pairs in different orders and produced the same primary ranks at Recall@1. The interval conditions on the fixed gallery and seed set. It does not cover a newly sampled gallery, different domain, model family or encoder training run. The findings concern retrieval using these frozen representations. Absolute rates from the earlier 200-image gallery are not directly comparable to those on this 1,000-image gallery.

## Tóm tắt tiếng Việt

**PASS.** Trên 1,000 ảnh COCO mới đối với TinyMind, PLS-SVD đạt 9.16% Recall@1, so với 4.98% của PCA + Procrustes. Chênh lệch +4.18 điểm phần trăm, khoảng tin cậy ghép cặp 95% [+3.24, +5.14]. Kiểm tra parity EXP015A khớp chính xác cả 36 giá trị cũ. Đối chứng xáo cặp đạt 0.12%. Kết quả áp dụng cho gallery và các bộ mã hóa đã cố định.
