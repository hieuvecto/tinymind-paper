> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# EXP013A · Collective alignment with a training-only CLIP image view

The original plan authorizes this exploratory screen from `revision-withheld`. Preserve EXP015A INCONCLUSIVE and EXP015B PASS. Commit this protocol before implementation and scoring. Run cached and offline on CPU with one BLAS thread and a 30-minute limit. Abort if a necessary cache is missing. Verify the used split/index order and exact EXP006A and EXP008A fingerprints from pinned Git. Read source Flickr8k MiniLM text, DINOv2 image and CLIP image, and COCO validation MiniLM and DINOv2 only. Do not open CLIP text, target CLIP or EXP015B data. No encoder execution, downloads, COCO fitting, or method selection.

## Condition and methods

Primary 256 pairs, 32 dimensions, Flickr8k train seed orders 60611, 60612, 60613 and caption ordinal zero from the exact EXP015A permutation. At 800/32 use a single full source set, with seed 60611 as its representative. Other full-set permutations only check numerical consistency. Historical gallery has 200 COCO images and the original five queries each. Preserve the original caption equivalence classes, stable descending cosine ranks and gallery index tie break. Image features never include gallery captions.

First run exact EXP015A M4 PLS-SVD at both 256/32 and 800/32 for all three seeds. Require R@1/5/10, MRR, mAP and first-hit median against the original archived CSV within absolute 1e-12. Expected R@1 is 12.7%, 13.0%, 14.5% at 256/32 and 19.3% mean at 800/32. Stop on failure.

Center each source view using only its own fit mean in float64. For each pair of views calculate Cij = Xi.T @ Xj / (n-1) and divide by its Frobenius norm. Reject zero or nonfinite block norms. Form the symmetric matrix with zeros in diagonal blocks and the normalized off-diagonal blocks and their transposes. Keep the top 32 algebraic eigenvectors, rejecting insufficient positive rank at tolerance `matrix_width * eps64 * max(1, abs(largest_eigenvalue))`. Split feature rows into projections. No eigenvalue weighting. Inference is exactly the X and Y means and projection blocks, and the same cosine rank scorer.

## Controls

Remove Z entirely for a two-view eigensolve and compare its scores to exact M4. Require max absolute cosine error <= 1e-12 and zero inversions with a reference score separation > 1e-12. Log exact rank disagreements and retain original tie rules. Stop on failure before scoring the collective arms. Apply the same tolerance and material-rank rule to the full-set permutation consistency controls. For each full fit, check removal of Z by serializing and reading only the four X/Y arrays. Require identical ranks and record maximum cosine difference.

Derange only source Z with the EXP015A cyclic derangement helper and PCG64 SeedSequence([131021, seed, 256]) at primary. At 800 use one fixed original-ID derangement from SeedSequence([131021, 60611, 800]) across all three input reorderings. Convert original IDs to current row positions. Require bijection and zero fixed points, record fingerprints, preserve original X–Y pairing. CLIP pretraining supplies extra training supervision.

## Inference and completion

Primary effect is aligned collective minus M4 R@1 at 256/32. Average five caption outcomes within each original COCO image, difference per seed and image, average fixed-seed differences within image. Use 10,000 paired PCG64 draws (131031) over the 200 images, shared across contrasts, fixed gallery and fitted seeds, percentile 95% limits. PASS if delta >= +2 percentage points and lower limit > 0. FAIL if upper limit < +2 pp. Otherwise INCONCLUSIVE. INVALID for parity, fitted-rank, leakage, numerical integrity or control failure. Report aligned minus shuffled Z separately with paired CI. Attribution to correctly paired Z requires primary PASS and a strictly positive lower bound against shuffled Z. Secondary results cannot change the decision.

Preserve complete per-seed metrics, grouped counts, CI, parity and control evidence. Separate cache validation, fit, projection and retrieval time, process peak RSS and fitted-array bytes. Report both training fit retained arrays (including Z where used) and four-array inference payload. Commit implementation and tests after this protocol. Commit measured results, reproduction, report, README row and checksums after execution. Open one private PR; no merge, release or another experiment.
