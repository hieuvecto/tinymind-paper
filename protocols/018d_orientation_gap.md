> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP018D · Do pooling preferences follow transposed inputs?

Base revision-withheld. This is a post-hoc screen prompted by EXP018C on the same gallery. No new holdout, optimization, encoder training, deployment or independent replication claim. Commit protocol before extraction, implementation and tests next, then evidence.

## Inputs and transformations

Verify EXP017A, EXP018A/B/C archives, private ledger, pixel and file hashes, exact model files, input and feature hashes using historical routines. Reuse EXP018C's 5075-image training union in archived order, Flickr8k prefix of 800 ordered by 60611 and first 2400 additions per draw 61601, 61602, 61603. Use caption ordinal zero. Reuse EXP017A's 1000 COCO images with five captions each, original order, text and relevance. Use sentence-transformers/all-MiniLM-L6-v2 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, 256-token cap, masked mean and unit normalization. Reuse training text and recompute gallery text in batches of 32. Check both hashes.

Freeze facebook/dinov2-small ed25f3a31f01632728cabb09d1542f84ab7b0056 in float32 CPU eval mode. Original slow BitImageProcessor, RGB, bicubic shortest side 256, center crop 224 square, scale 1/255, ImageNet means and SDs. Use three input conditions identically in training and evaluation.

- Original uses native embedding and verified original features from EXP018B/C and earlier caches.
- Pixel exchanges the two spatial axes of the processed image before convolution, without interpolation. Both patch coordinates and within-patch coordinates transpose.
- Grid projects unmodified pixels first. Transpose the row and column dimensions of the 16 by 16 projected content raster before prepending original CLS and adding the original interpolated positions. Do not change within-patch orientation. No intervention changes the positional encoding.

Cross each with full, horizontal and vertical. Model-coordinate horizontal joins adjacent columns, vertical joins adjacent rows. Reuse EXP018C fixed maps and arithmetic means of unnormalized states after block 3 with CLS fixed and pairs ordered by first raster index. Preserve all 12 blocks and the original final LayerNorm once. Read CLS. Cache block-3 states in memory for all three suffixes of each batch. Cache intervention-specific CLS arrays privately. Use batch 16 including a short tail for new features. One single-thread process per intervention (pixel core 0, grid core 1). Allow four hours and 3 GiB private scratch. No network or GPU.

## Hard gates and order

1. Test labeled coordinate tensors, both pixel axes including within-patch mapping and the independent grid permutation. Check pair coverage exactly once. On the first three COCO images for each intervention and path verify the actual input mapping, original positional addition and single leading CLS, trace calls in order to all 12 blocks and final norm. Require 257 tokens at blocks 1–3, 257 full or 129 pooled thereafter. Compare block-4 inputs to independent 2D slicing, check CLS exactly. Transpose the already encoded block-3 raster only as a control, swap axis, transpose the rectangular pooled raster back and require exact tensor equality.
2. On these same probes randomly permute only the 128 pooled tokens before block 4 using one common PCG64(61805) permutation. Require final normalized CLS max absolute difference <=0.001 and cosine >=0.99999. Use the same tolerances for batched versus standalone CLS on those probes for each arm. Require exact coordinate operations, full original CLS max absolute difference <=1e-6 against native inference. Block on unresolved parity, nonfinite values, coverage, indexing or numerical failures.
3. Verify original full, horizontal and vertical training/gallery feature hashes. Refit and score original arms first, require EXP018C paired input and rank hashes, all 9000 image counts and six summary errors <=1e-12. Then extract pixel and grid, score pixel then grid. Within each intervention order full, horizontal, vertical, draws ascending. Fit separate direct 32D PLS-SVD projections on each draw's 3200 training pairs only using EXP018C float64 routines. Center, project and unit normalize. Rank by descending cosine with stable ties by gallery order. Report R@1/5/10, MRR, mAP, median rank, per-image counts and fingerprints.

## Decisions

For each input let G be horizontal minus vertical text-to-image Recall@1 in percentage points. Primary G_pixel PASS if paired 95% CI upper < 0, FAIL if lower > 0, otherwise INCONCLUSIVE. Only describe a reversal if the verified G_original is positive with lower > 0 and the primary passes. Report G_original, G_grid, G_pixel, changes of grid and pixel from original, pixel minus grid, and both pooled paths minus their own full control per input. Include absolute scores and per-draw effects. No secondary decision overrides the primary.

Average paired hit differences within image across five captions and three fixed fits. Use one common PCG64(61804) integer matrix (10000,1000) resampling original images with replacement, fixed fits and gallery negatives, linear percentile intervals at 2.5 and 97.5%. Diagnostic intervals are descriptive without multiplicity adjustment. No inference that positional embeddings alone cause a gap. Report resources, limitations, failed checks, trace evidence, independent numerical reconstruction, checksums, reproduction instructions, figure, report and one README row. Stop at linked PR.
