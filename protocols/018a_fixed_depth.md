> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP018A · Fixed-depth DINOv2 screen

Base revision-withheld. Commit protocol → implementation and tests → results. Reuse EXP017A as a screen. No adaptive exits, distillation, tuning, training the encoder, gallery selection or new holdout. Offline CPU, float32 eval/inference mode, one thread per process. Allow two concurrent processes pinned to cores 0 and 1 for extraction, then benchmark alone on core 0. Plan up to four hours and 3 GiB private temporary space.

## Locked inputs and fits

Verify EXP017A checksums and private mapping, JPEG and RGB hashes, exact EXP016C ledger, additions, original EXP006A prefix and model fingerprints via the previous input routines. Use facebook/dinov2-small at ed25f3a31f01632728cabb09d1542f84ab7b0056 with the archived slow BitImageProcessor (RGB, bicubic shortest side 256, 224 center crop, rescale 1/255, ImageNet means and SDs). Use sentence-transformers/all-MiniLM-L6-v2 at 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, EXP017A masked mean, L2, 256-token cap, batches of 32. Verify exact text and depth-12 gallery feature hashes after float64 conversion.

Keep EXP017A's 800-pair prefix ordered by 60611 plus first 2400 additions from each fixed 61601, 61602, 61603 draw, caption ordinal zero. Reuse original cached training CLS at 12 and text. Extract depths 6 and 9 together on the unique training union in batches of 16, prefix then sorted addition indices. Use the same original 12-block model with hidden states on the 1000 frozen COCO images singly in ledger order. At each intermediate tap apply the checkpoint final LayerNorm once to raw tokens then take CLS. At 12 use last_hidden_state CLS as returned. Cache only in private storage. No reselection.

## Execution and parity gates

Require exactly 12 layers. Standalone forward uses embeddings, only the first d blocks, then the original final LayerNorm once, CLS. On the first three gallery images compare raw and normalized outputs at 12, 9 and 6 to original full forward hidden-state taps and original last_hidden_state at 12. Require finite max absolute error <= 1e-6, rtol zero. Hook all blocks and final norm outside timing. Require exactly 1..d in order and one final norm. Remove hooks before benchmarking. Stop on any unresolved mismatch.

Fit direct 32D PLS-SVD separately for each depth and draw using EXP017A training-only routines. Evaluate 12 first, then primary 9, diagnostic 6, draws ascending. Require exact full-depth paired training hashes, ranking hashes, every image hit count, and six archived summary errors <=1e-12 before reduced-depth scoring. Use stable descending cosine, gallery index ties, 5000 text queries, one relevant image per query after verified cross-image caption exclusion. Record R@1/5/10, MRR, mAP, median rank, fingerprints, per-image R@1 counts.

## Inference and resource gates

For 9−12 and separately 6−12 average paired hit differences within image across five captions and three fixed draws. PCG64(61801) common integer indices shape (10000,1000), resample images with replacement, fixed gallery and fits, linear percentile 95% CI in percentage points. Report per-draw differences. Primary quality PASS if lower > −1.00 pp, FAIL if upper < −1.00 pp, else INCONCLUSIVE. Apply strict inequalities to unrounded values.

After offline work, benchmark actual standalone paths with one resident model, no diagnostic hooks or cached features. Batch one. Warm all depths in order 12,9,6 on gallery ordinals 0,1,2 respectively cycling draws by image (three warmups per depth). Reuse EXP017A schedule, PCG64(61703) first 60 permuted indices, three ordered heads per image, cyclic shift by image position plus head index, replacing Small/Large/DINO by 6/9/12. Verify against timing ledger. Time local JPEG read through RGB, preprocessing, real forward, centered fitted image projection and unit normalization. Outside timer compare vectors to normalized gallery projections (atol 1e-6, rtol zero). Report raw observations, pooled p50 and p95, actual loaded parameter and buffer bytes, heads, offline costs and peak memory separately. No storage savings or end-to-end search inference.

Cost PASS iff p50(12)/p50(9) >= 1.20, else FAIL. Overall PASS if both pass, FAIL if either fails, else INCONCLUSIVE. Depth 6 cannot affect decisions. Block on unresolved parity, isolation, integrity or nonfinite results. Archive checks, provenance, commands, limitations, quality/latency figure and one README row. Stop at PR.
