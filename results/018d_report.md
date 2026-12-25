> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP018D · Does transposing the image reverse the pooling preference?

**Primary FAIL.** Horizontal pooling retained a **+2.65 percentage point** Recall@1 advantage over vertical after pixel transposition (paired 95% CI **+1.79 to +3.54**). The registered hypothesis predicted a negative gap. All three draws had positive gaps. The lower endpoint exceeds zero, so the failure rule applies.

Both transposes narrowed the original +5.37 pp gap. Neither reversed it. Even without pooling, mean recall fell from 12.31% to 9.48% with pixel transposition and to 6.31% with grid transposition. The smallest gap occurred under the condition with the lowest absolute recall. A smaller gap alone therefore provides little guidance about how to improve retrieval.

| Input | Full R@1 | Horizontal R@1 | Vertical R@1 | Horizontal − vertical (pp) | Paired 95% CI (pp) |
|---|---:|---:|---:|---:|---:|
| Original | 12.31% | 11.29% | 5.92% | +5.37 | [+4.11, +6.66] |
| Pixel transpose | 9.48% | 5.27% | 2.62% | +2.65 | [+1.79, +3.54] |
| Projected grid transpose | 6.31% | 3.09% | 1.99% | +1.10 | [+0.43, +1.80] |

Recall and orientation gap (historical reference `018d_orientation_gap.png`)

## Paired differences

G denotes horizontal minus vertical. Each pooled comparison uses the full control under the same input intervention. Differences use unrounded rates. All entries below are percentage points.

| Contrast | 61601 | 61602 | 61603 | Mean | Paired 95% CI |
|---|---:|---:|---:|---:|---:|
| G original | +5.42 | +5.52 | +5.16 | +5.37 | [+4.11, +6.66] |
| G pixel | +2.54 | +2.46 | +2.94 | +2.65 | [+1.79, +3.54] |
| G grid | +1.10 | +1.04 | +1.16 | +1.10 | [+0.43, +1.80] |
| G pixel − original | -2.88 | -3.06 | -2.22 | -2.72 | [-4.24, -1.17] |
| G grid − original | -4.32 | -4.48 | -4.00 | -4.27 | [-5.65, -2.85] |
| G pixel − grid | +1.44 | +1.42 | +1.78 | +1.55 | [+0.53, +2.57] |
| original horizontal − full | -1.06 | -1.04 | -0.98 | -1.03 | [-2.26, +0.18] |
| original vertical − full | -6.48 | -6.56 | -6.14 | -6.39 | [-7.81, -5.01] |
| pixel horizontal − full | -4.26 | -4.42 | -3.96 | -4.21 | [-5.29, -3.17] |
| pixel vertical − full | -6.80 | -6.88 | -6.90 | -6.86 | [-8.07, -5.67] |
| grid horizontal − full | -3.30 | -3.32 | -3.06 | -3.23 | [-4.15, -2.29] |
| grid vertical − full | -4.40 | -4.36 | -4.22 | -4.33 | [-5.30, -3.39] |

The pixel gap exceeded the grid gap by 1.55 pp (95% CI +0.53 to +2.57). The two interventions treat within-patch orientation differently. Their contrast shows sensitivity to that difference in this pipeline, while the accompanying loss in full-control performance cautions against attributing the pooled results to a single mechanism.

## Computational record

All 27 condition-by-draw fits completed. The separate numerical verifier (historical reference `../scripts/018d_verify.py`) reconciled 27,000 per-image counts, all 12 contrasts, 36 draw differences and the primary decision. No failed conditions, skips or unresolved execution blockers remain.

The [CPU run](018d_environment.json) took 2,000.64 seconds wall time. Each single-threaded process used one pinned core and loaded 88,226,304 DINOv2 parameter bytes. The controller used 1,986.45 CPU seconds and the grid worker used 1,910.97 CPU seconds. Both recorded 929,800 KiB peak RSS individually. These peaks are per process. Pixel extraction took 1,605.96 s for training and 305.56 s for the gallery. Grid extraction took 1,609.55 s and 303.01 s concurrently. MiniLM query encoding took 30.27 s. The original feature acquisition cost is excluded.

The first three blocks ran once per transformed batch. Each batch's prefix stayed in memory for all three suffixes. Private float32 CLS payloads totalled 27,993,600 bytes per intervention, excluding array headers. No raw images, captions or trained weights are included here.

## How the two transposes differ

For each source patch with row and column (r, c) and internal coordinates (u, v), the pixel transpose moves it to (c, r) and exchanges (u, v) with (v, u). The operation is an exact exchange of the processed square tensor's axes before patch projection. The grid intervention projects the original pixels first, then moves that projected vector to (c, r). It leaves the internal orientation intact. Both assign the unchanged positional encoding at the destination. Each intervention is applied in training and evaluation with unchanged captions and image identities.

The model axes define pooling. Horizontal combines adjacent columns and vertical combines adjacent rows after block 3. The two 50% paths each pool 256 patch states into 128 averages, with a single preserved CLS. Full keeps all 257 tokens. All paths execute all 12 DINOv2-Small blocks and apply the original final LayerNorm once before reading CLS.

## Execution evidence

The [protocol](../protocols/018d_orientation_gap.md) at `revision-withheld` followed base `revision-withheld`. The [implementation](../experiments/018d_orientation_gap.py) at `revision-withheld` preceded extraction. Inputs (historical reference `018d_inputs.json`) include the pinned revisions, verified gallery and original feature hashes. [Original parity](018d_parity.json) preceded intervention scoring. All nine original training pair fingerprints, complete ranking hashes, 9,000 per-image hit counts and 54 summary metrics matched EXP018C.

Seven tests (historical reference `../logs/018d_tests.log`) cover labeled pixel and projected grids, coordinate placement, pair coverage, CLS preservation and decision boundaries. The [real-model controls](018d_controls.json) cover three gallery images for every combination, with 324 block calls. The original and independently reconstructed position assignments matched exactly. Every pooled block-4 input agreed with direct two-dimensional slicing. Swapping the pooling axis on the transposed block-3 raster and undoing the resulting rectangular permutation recovered the original tensors exactly. This last transpose was an indexing check only.

The 27 batched and standalone CLS comparisons agreed exactly. Across 18 pooled probes, permuting the 128 pooled tokens before block 4 while keeping CLS fixed changed final CLS by at most 0.00001747 in absolute value, within 0.001. The minimum cosine exceeded 0.99999. This is numerical agreement on fixed probes. It does not show invariance to moving contents relative to their position vectors earlier in the model.

## Inference and scope

Each input and arm used its own 32D direct PLS-SVD refit per fixed draw using only 3,200 Flickr8k pairs, MiniLM caption ordinal zero and frozen image features. No COCO data entered fitting. The 5,000 queries rank the original 1,000 identities by stable cosine order. Each image contributes 15 caption-by-fit hits to a paired comparison. The intervals use the same 10,000 PCG64(61804) draws over original image identities, with linear percentile endpoints and fixed fits and gallery negatives. [Counts](018d_groups.csv), [metrics](018d_metrics.csv) and [unrounded estimates](018d_screen.json) preserve all arms and draws.

This question arose after seeing EXP018C on the same data. The diagnostic intervals are descriptive without multiplicity adjustment. They omit variation from other galleries, model families and training draws. Both transposes change the relationship between content, positions and learned visual priors. The difference between interventions measures sensitivity to how transposition is applied across the fitted pipeline. It cannot isolate positional embeddings as a cause. This study provides no independent replication or deployment evidence.

See [reproduction commands](../protocols/018d_reproduction.md), execution log (historical reference `../logs/018d_execution.log`), numerical checks (historical reference `../logs/018d_verify.log`) and checksums (historical reference `../manifests/018d_SHA256SUMS`). The separate numerical implementation is internal. Full replay requires authorized private assets.
