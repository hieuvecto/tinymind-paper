# Historical dependencies

Use [Quick Start](README.md#quick-start) for executable checks. Only the root SHA256SUMS covers this export. Original checksum lists under manifests record private ledger hashes. They refer to withheld indexes and cannot verify this tree.

The following literal references in notes, source and frozen lists are absent or refer to runtime outputs. Some use historical paths or patterns. Dynamic names, private Git revisions, asset directories and caches also require reconstruction. The presence of a script does not establish that its dependencies are available.

| Historical name | Referenced by |
|---|---|
| `006a_cache_manifest.json` | [006a_flickr8k_alignment.py](experiments/006a_flickr8k_alignment.py), [007a_frozen_latent_prediction.py](experiments/007a_frozen_latent_prediction.py), [007b_frozen_procrustes_residual.py](experiments/007b_frozen_procrustes_residual.py), [008a_coco_transfer.py](experiments/008a_coco_transfer.py), [006a_encode.py](scripts/006a_encode.py) |
| `006a_model_manifest.json` | [006a_reproduction.md](protocols/006a_reproduction.md), [006a_encode.py](scripts/006a_encode.py) |
| `008a_cache_manifest.json` | [008a_coco_transfer.py](experiments/008a_coco_transfer.py), [008a_encode.py](scripts/008a_encode.py), [009a_encode_regions.py](scripts/009a_encode_regions.py) |
| `009a_cache_manifest.json` | [009a_reproduction.md](protocols/009a_reproduction.md), [009a_encode_regions.py](scripts/009a_encode_regions.py) |
| `011a_cache_manifest.json` | [011a_encode.py](scripts/011a_encode.py) |
| `015b_cache_manifest.json` | [015b_independent_shared_subspace.py](experiments/015b_independent_shared_subspace.py) |
| `015b_selection_manifest.json` | [015b_select.py](scripts/015b_select.py) |
| `experiments/009a_semantic_region_prediction.py` | [009a_reproduction.md](protocols/009a_reproduction.md) |
| `experiments/011a_final_evaluation.py` | [011a_reproduction.md](protocols/011a_reproduction.md) |
| `manifests/0*_SHA256SUMS` | [008a_reproduction.md](protocols/008a_reproduction.md), [009a_reproduction.md](protocols/009a_reproduction.md), [011a_reproduction.md](protocols/011a_reproduction.md) |
| `manifests/006a_SHA256SUMS` | [006a_reproduction.md](protocols/006a_reproduction.md) |
| `manifests/006a_model_manifest.json` | [008a_coco_transfer.py](experiments/008a_coco_transfer.py), [012a_local_pls_correction.py](experiments/012a_local_pls_correction.py), [013a_collective_alignment.py](experiments/013a_collective_alignment.py), [015a_shared_latent_subspace.py](experiments/015a_shared_latent_subspace.py), [015b_independent_shared_subspace.py](experiments/015b_independent_shared_subspace.py), [016a_compact_encoder_distillation.py](experiments/016a_compact_encoder_distillation.py), [016c_ridge_scaling.py](experiments/016c_ridge_scaling.py), [006a_reproduction.md](protocols/006a_reproduction.md), [016a_reproduction.md](protocols/016a_reproduction.md), [016c_reproduction.md](protocols/016c_reproduction.md), [017a_reproduction.md](protocols/017a_reproduction.md), [018a_reproduction.md](protocols/018a_reproduction.md), [018b_reproduction.md](protocols/018b_reproduction.md), [018c_reproduction.md](protocols/018c_reproduction.md), [018d_reproduction.md](protocols/018d_reproduction.md), [018e_reproduction.md](protocols/018e_reproduction.md), [018f_reproduction.md](protocols/018f_reproduction.md), [008a_encode.py](scripts/008a_encode.py), [009a_encode_regions.py](scripts/009a_encode_regions.py), [011a_encode.py](scripts/011a_encode.py) |
| `manifests/006a_source_ledger.json` | [006a_reproduction.md](protocols/006a_reproduction.md) |
| `manifests/009a_SHA256SUMS` | [015b_select.py](scripts/015b_select.py) |
| `manifests/009a_sources.json` | [009a_reproduction.md](protocols/009a_reproduction.md) |
| `manifests/011a_dataset.json` | [016c_select.py](scripts/016c_select.py) |
| `manifests/012a_SHA256SUMS` | [012a_reproduction.md](protocols/012a_reproduction.md), [012a_report.md](results/012a_report.md) |
| `manifests/013a_SHA256SUMS` | [013a_reproduction.md](protocols/013a_reproduction.md), [013a_report.md](results/013a_report.md) |
| `manifests/015a_SHA256SUMS` | [015a_reproduction.md](protocols/015a_reproduction.md) |
| `manifests/015b_SHA256SUMS` | [015b_reproduction.md](protocols/015b_reproduction.md) |
| `manifests/015b_cache_manifest.json` | [015b_report.md](results/015b_report.md) |
| `manifests/015b_index.json` | [015b_FROZEN_SHA256SUMS](manifests/015b_FROZEN_SHA256SUMS), [015b_reproduction.md](protocols/015b_reproduction.md), [016c_select.py](scripts/016c_select.py), [017a_select.py](scripts/017a_select.py) |
| `manifests/015b_rejections.jsonl` | [015b_FROZEN_SHA256SUMS](manifests/015b_FROZEN_SHA256SUMS) |
| `manifests/015b_selection_manifest.json` | [015b_FROZEN_SHA256SUMS](manifests/015b_FROZEN_SHA256SUMS), [015b_report.md](results/015b_report.md), [016c_select.py](scripts/016c_select.py), [017a_select.py](scripts/017a_select.py) |
| `manifests/016a_SHA256SUMS` | [016a_reproduction.md](protocols/016a_reproduction.md), [016a_report.md](results/016a_report.md) |
| `manifests/016b_SHA256SUMS` | [016b_reproduction.md](protocols/016b_reproduction.md), [016b_report.md](results/016b_report.md) |
| `manifests/016c_SHA256SUMS` | [016c_reproduction.md](protocols/016c_reproduction.md), [016c_report.md](results/016c_report.md) |
| `manifests/016d_SHA256SUMS` | [016d_reproduction.md](protocols/016d_reproduction.md), [016d_report.md](results/016d_report.md) |
| `manifests/017a_SHA256SUMS` | [018a_fixed_depth.py](experiments/018a_fixed_depth.py), [017a_reproduction.md](protocols/017a_reproduction.md), [018a_reproduction.md](protocols/018a_reproduction.md), [018b_reproduction.md](protocols/018b_reproduction.md), [018c_reproduction.md](protocols/018c_reproduction.md), [017a_report.md](results/017a_report.md) |
| `manifests/017a_index.json` | [017a_independent_direct.py](experiments/017a_independent_direct.py), [018a_fixed_depth.py](experiments/018a_fixed_depth.py), [018b_spatial_merge.py](experiments/018b_spatial_merge.py), [018c_adaptive_pairing.py](experiments/018c_adaptive_pairing.py), [018d_orientation_gap.py](experiments/018d_orientation_gap.py), [018e_holdout_replication.py](experiments/018e_holdout_replication.py), [017a_FROZEN_SHA256SUMS](manifests/017a_FROZEN_SHA256SUMS), [017a_reproduction.md](protocols/017a_reproduction.md), [017a_report.md](results/017a_report.md), [018e_select.py](scripts/018e_select.py) |
| `manifests/017a_selection.json` | [017a_independent_direct.py](experiments/017a_independent_direct.py), [017a_FROZEN_SHA256SUMS](manifests/017a_FROZEN_SHA256SUMS), [017a_report.md](results/017a_report.md), [018e_select.py](scripts/018e_select.py) |
| `manifests/018a_SHA256SUMS` | [018a_reproduction.md](protocols/018a_reproduction.md), [018b_reproduction.md](protocols/018b_reproduction.md), [018c_reproduction.md](protocols/018c_reproduction.md), [018a_report.md](results/018a_report.md) |
| `manifests/018b_SHA256SUMS` | [018b_reproduction.md](protocols/018b_reproduction.md), [018c_reproduction.md](protocols/018c_reproduction.md), [018b_report.md](results/018b_report.md) |
| `manifests/018c_SHA256SUMS` | [018c_reproduction.md](protocols/018c_reproduction.md), [018c_report.md](results/018c_report.md) |
| `manifests/018d_SHA256SUMS` | [018d_report.md](results/018d_report.md) |
| `manifests/018e_SHA256SUMS` | [018e_reproduction.md](protocols/018e_reproduction.md), [018e_report.md](results/018e_report.md) |
| `manifests/018e_index.json` | [018e_holdout_replication.py](experiments/018e_holdout_replication.py), [018f_flickr30k_holdout.py](experiments/018f_flickr30k_holdout.py), [018e_FROZEN_SHA256SUMS](manifests/018e_FROZEN_SHA256SUMS), [018e_reproduction.md](protocols/018e_reproduction.md), [018e_report.md](results/018e_report.md), [018f_select.py](scripts/018f_select.py) |
| `manifests/018e_selection.json` | [018e_holdout_replication.py](experiments/018e_holdout_replication.py), [018e_FROZEN_SHA256SUMS](manifests/018e_FROZEN_SHA256SUMS), [018e_reproduction.md](protocols/018e_reproduction.md), [018e_report.md](results/018e_report.md), [018f_select.py](scripts/018f_select.py) |
| `manifests/018f_SHA256SUMS` | [018f_reproduction.md](protocols/018f_reproduction.md), [018f_report.md](results/018f_report.md) |
| `manifests/018f_index.json` | [018f_flickr30k_holdout.py](experiments/018f_flickr30k_holdout.py), [018f_FROZEN_SHA256SUMS](manifests/018f_FROZEN_SHA256SUMS), [018f_reproduction.md](protocols/018f_reproduction.md), [018f_report.md](results/018f_report.md) |
| `manifests/018f_selection.json` | [018f_flickr30k_holdout.py](experiments/018f_flickr30k_holdout.py), [018f_FROZEN_SHA256SUMS](manifests/018f_FROZEN_SHA256SUMS), [018f_reproduction.md](protocols/018f_reproduction.md), [018f_report.md](results/018f_report.md) |
| `manifests/SHA256SUMS` | [008a_reproduction.md](protocols/008a_reproduction.md), [009a_reproduction.md](protocols/009a_reproduction.md), [011a_reproduction.md](protocols/011a_reproduction.md) |
| `scripts/011a_resource_summary.py` | [011a_reproduction.md](protocols/011a_reproduction.md) |
| `scripts/016b_plot.py` | [016b_reproduction.md](protocols/016b_reproduction.md) |
| `scripts/016b_verify_results.py` | [016b_reproduction.md](protocols/016b_reproduction.md) |
| `scripts/016c_archive.py` | [016c_reproduction.md](protocols/016c_reproduction.md) |
| `scripts/016d_archive.py` | [016d_reproduction.md](protocols/016d_reproduction.md) |
| `scripts/017a_archive.py` | [017a_reproduction.md](protocols/017a_reproduction.md), [017a_report.md](results/017a_report.md) |
| `scripts/018a_verify.py` | [018a_reproduction.md](protocols/018a_reproduction.md), [018a_report.md](results/018a_report.md) |
| `scripts/018b_verify.py` | [018b_reproduction.md](protocols/018b_reproduction.md) |
| `scripts/018c_verify.py` | [018c_reproduction.md](protocols/018c_reproduction.md) |
| `scripts/018d_verify.py` | [018d_reproduction.md](protocols/018d_reproduction.md), [018d_report.md](results/018d_report.md) |
| `scripts/018e_verify.py` | [018e_reproduction.md](protocols/018e_reproduction.md) |
| `scripts/018f_verify.py` | [018f_reproduction.md](protocols/018f_reproduction.md) |
| `scripts/verify_006a_replay.py` | [006a_reproduction.md](protocols/006a_reproduction.md) |
| `scripts/verify_008a_replay.py` | [008a_reproduction.md](protocols/008a_reproduction.md) |
| `scripts/verify_009a_replay.py` | [009a_reproduction.md](protocols/009a_reproduction.md) |
| `scripts/verify_011a_replay.py` | [011a_reproduction.md](protocols/011a_reproduction.md) |
| `selection_manifest.json` | [015b_independent_shared_subspace.py](experiments/015b_independent_shared_subspace.py) |
| `tests/test_006a_flickr8k_alignment.py` | [006a_reproduction.md](protocols/006a_reproduction.md) |
