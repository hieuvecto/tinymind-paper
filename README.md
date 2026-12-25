# TinyMind v1.1 · Text-to-image retrieval

[**Read the v1.1 technical report**](https://doi.org/10.5281/zenodo.25630292) · [Evidence snapshot used in the report](https://github.com/hieuvecto/tinymind-paper/tree/611d76d0545eb6292555ab1ec792052a66306b9d)

Can a learned projection align frozen text and image encoders? How much CPU time can we save when adding images to the gallery? These experiments measure whether a caption retrieves a relevant image at rank one (Recall@1). They do not establish general knowledge transfer.

## Key findings

- **Alignment improved retrieval on COCO.** In 015B, PLS-SVD reached 9.16% Recall@1 versus 4.98% for PCA with scaled Procrustes on 1,000 images. The paired gain was 4.18 percentage points (95% interval 3.24 to 5.14).
- **Horizontal pooling met both gates on a fresh COCO gallery.** In 018E, keeping 75% of patch tokens after block three yielded 1.214× warm CPU ingestion speed. The change of −0.027 points (−0.707 to 0.673) cleared the −1 point quality margin.
- **Flickr30k exposed a limitation.** In 018F the same rule lost 1.447 points (−2.260 to −0.620). The interval lies below zero and crosses the −1 margin, leaving quality inconclusive despite a speed pass. No dataset interaction was tested.

The alignment and pooling experiments use different contrasts. Their gains cannot be added.

## Public replay coverage

**14/15 decisions recalculated · 3 PASS, 7 FAIL, 4 INCONCLUSIVE.** **EXP018F is historical INCONCLUSIVE and unavailable for public numerical replay.** The image counts and timing observations are withheld pending redistribution clarification. The independently generated schedule records the plan alone.

[Earlier v1.0 report](https://doi.org/10.5281/zenodo.25471057)

## Quick Start

From the export root, use Linux x86-64, GNU coreutils and CPython 3.12.14 with NumPy 2.3.5 installed. The first command checks each file against the supplied manifest. The second runs the offline audit and also checks integrity.

```sh
sha256sum --check --strict --quiet SHA256SUMS
python -IB replay.py
```

If needed, provision first with `python -m pip install --no-index --find-links "$WHEELS" -r requirements.txt` using a trusted local wheel directory. No Git history, dataset, weights, network or GPU is needed for replay. Expect 14 recalculated results and one unavailability notice and exit code zero. A scientific FAIL is a reproduced result. A checksum or numerical mismatch stops the program.

**Only the commands above are required for public replay.** Commands under protocols and results are historical private procedures. See [missing dependencies](REFERENCES.md) before reading them.

The GitHub Actions check needs network access for checkout and Python dependency setup. It then runs the audit in a separate network namespace. The local commands above work independently of Actions.

## Architecture

| Stage | Operation |
|---|---|
| Training pairs | Select Flickr8k images and their first captions. Fit preprocessing and projection heads on training data only. |
| Text branch | Frozen MiniLM-L6-v2 → masked mean → 384-dimensional representation → text projection. |
| Image branch | RGB crop → frozen DINOv2-S → 384-dimensional CLS representation → image projection. Compact paths test MobileNetV3. Pooling paths combine adjacent patch tokens inside DINOv2. |
| Retrieval | Normalize projected vectors, compare each caption with the gallery by cosine similarity, and score the first relevant rank. Some protocols accept multiple images for equivalent captions. |
| Evaluation | Group five captions per image. Average paired differences over fixed fits before resampling images. Time warm batch-one JPEG decoding through image projection separately from text encoding and search. |

The alignment studies vary the projection method. 013A adds a training-only CLIP view. The compact encoders and token reductions address image-side cost. See the linked reports for path-specific controls.

## All 15 historical outcomes

**3 PASS · 7 FAIL · 5 INCONCLUSIVE.** Differences and 95% percentile intervals are in percentage points of Recall@1, first arm minus second. Decisions follow each protocol's registered rule. Extra gates show why a faster path can still fail. Gallery codes identify shared evaluation sets.

| Report | Gallery | Contrast | Δ pp [95% CI] | Decision | Extra gates |
|---|---|---|---:|---|---|
| [012A](results/012a_report.md) | 008A | Local correction vs PLS-SVD | +0.067 [-0.933, +1.067] | FAIL | — |
| [013A](results/013a_report.md) | 008A | Collective alignment vs PLS-SVD | +0.167 [-1.133, +1.467] | FAIL | — |
| [015A](results/015a_report.md) | 008A | Regularized CCA vs PCA/Ridge | +2.233 [-0.167, +4.700] | INCONCLUSIVE | — |
| [015B](results/015b_report.md) | 015B | PLS-SVD vs PCA/scaled Procrustes | +4.180 [+3.240, +5.140] | PASS | — |
| [016A](results/016a_report.md) | 008A | Distilled student vs teacher | -7.800 [-11.900, -3.800] | FAIL | quality FAIL, efficiency PASS |
| [016B](results/016b_report.md) | 008A | Tuned vs frozen GELU | +0.033 [-0.200, +0.267] | FAIL | quality FAIL, efficiency PASS |
| [016C](results/016c_report.md) | 008A | Ridge at 3,200 vs 800 pairs | +1.533 [-0.200, +3.400] | INCONCLUSIVE | quality FAIL |
| [016D](results/016d_report.md) | 008A | Large vs Small Ridge | -0.433 [-3.033, +2.100] | INCONCLUSIVE | quality FAIL, cost PASS |
| [017A](results/017a_report.md) | 017A | Large vs Small direct | +1.413 [+0.440, +2.387] | INCONCLUSIVE | — |
| [018A](results/018a_report.md) | 017A | 9 vs 12 blocks | -8.507 [-9.913, -7.113] | FAIL | quality FAIL, cost PASS |
| [018B](results/018b_report.md) | 017A | 75% vs full tokens | -0.160 [-0.967, +0.660] | PASS | quality PASS, cost PASS |
| [018C](results/018c_report.md) | 017A | Adaptive vs horizontal at 50% | -1.073 [-1.913, -0.227] | FAIL | benefit FAIL, quality INCONCLUSIVE, cost PASS |
| [018D](results/018d_report.md) | 017A | Horizontal vs vertical after transpose (reversal test) | +2.647 [+1.787, +3.540] | FAIL | — |
| [018E](results/018e_report.md) | 018E | 75% vs full tokens | -0.027 [-0.707, +0.673] | PASS | quality PASS, cost PASS |
| [018F](results/018f_report.md) | 018F | 75% vs full tokens | -1.447 [-2.260, -0.620] | Historical INCONCLUSIVE (unavailable) | quality INCONCLUSIVE, cost PASS |

008A is a reused 200-image COCO gallery. 015B, 017A and 018E each introduced 1,000 COCO images. 017A became development data for 018A–D. 018F uses a custom mixed-split Flickr30k gallery of 1,000 images. See [claims](claims.json) for arm means, seeds, thresholds and protocol links, and [history](HISTORY.md) for skips, failures, corrections and provenance limits.

## Reproducibility levels

1. **File integrity — executable.** Verify SHA256SUMS against the tree. Authenticate the manifest separately to establish origin.
2. **Numerical replay — executable.** Compare grouped hits with metric rows and [AUDIT004](audits/AUDIT004/matrix.json) through the frozen claim matrix. Recompute intervals with 5,000 draws for 015A and 10,000 otherwise, checking primary effects to 1e−10 pp. Check timing gates from pooled medians, deployment sizes and scheduled rounds where applicable.
3. **Full inference — conditional and untested here.** [Authorized reconstruction](INPUTS.md) requires external assets, private mappings and replacement of historical Git checks. The export cannot recover embeddings, ranks, ties, relevance assignments or raw clocks from counts.

Intervals condition on fitted heads and gallery competitors. Repeated captions, gallery reuse and adaptive choices limit generalization. There is no familywise correction. CPU ratios do not measure service throughput. Private chronology and timestamps have no independent verification.

## Citation and reuse

Truong, H. P. (2026). *When Is Latent Reuse Enough? Cross-Modal Alignment, Token Merging, and the Limits of CPU-Efficient Retrieval* (Version 1.1). Zenodo. [10.5281/zenodo.25630292](https://doi.org/10.5281/zenodo.25630292)

The DOI identifies the report. When citing the research evidence, also include the experiment IDs and the SHA-256 digest of `SHA256SUMS` for the snapshot you used. See [CITATION.cff](CITATION.cff) for citation metadata.

Credit the upstream authors in [INPUTS.md](INPUTS.md). See [license scope](LICENSING.md) for MIT code, CC BY 4.0 documentation and exclusions. No blanket data license applies.
