# Evidence and authorized local reconstruction

The offline arithmetic check uses only pooled integer top-one hits and query denominators. Each study has one candidate total and one comparator total. For 100/200/400 pair studies, each total pools all 96 order-budget fit cells of its selected arm with equal weight. EXP021A uses three S3200 fits and one fixed D800 reference, so the rates have separate denominators. EXP021B/C compare one fit per arm. EXP023A has one selected fit against the 32 Random-100 reference fits. The stored differences are compared against exact-rate arithmetic. This calculation neither restores pairing nor generates a confidence interval.

| Input | Availability and recovery scope |
| --- | --- |
| Grouped hits, bootstrap and precision inputs | Withheld. The bootstrap requires authorized paired data grouped by owner and fit/order, original group order and registered streams. EXP023A also needs its fixed candidate hits, Random-100 references and the EXP022A archive with proxy fit order. Access requires permission to use the original private evidence. Aggregate hits cannot substitute for these inputs. |
| Flickr8k | Obtain from an authorized source after confirming the applicable photo, caption and use conditions. The original article and collection credit are listed below. Version-specific order, selection ledger, suffix positions and mappings are withheld. |
| COCO | Obtain authorized image and annotation data with the applicable terms. The original COCO gallery order, owner relevance, split and exclusion ledgers are withheld. Public source availability cannot reconstruct this exact gallery. |
| Frozen text and image features | The model references below identify model families. Exact historical preprocessing, weight and cache identities and hashes are withheld. Confirm authorization for the historical versions and cached derived features before attempting local recovery. |
| Weights, projected arrays and original training or extraction tools | Withheld. This package provides no model runtime. Full reconstruction requires an authorized historical workspace, source order, gallery ledger, environment, verified input bytes, archived code and its original registration checks. Reconstruction remains untested here. |
| Archived interval and audit summaries | This package supplies interval endpoints, documented outcomes and precision-proxy summary statistics. No saved replicate vector or exact histogram was found in the inspected records. Endpoint and width summaries do not provide the order statistics required to recalculate the percentiles. It excludes original logs, bootstrap totals or digests, per-cell metrics and timings, rank or prefix digests, order and seed identifiers, recordings, private links and Git history. |

For authorized local reconstruction, first reconcile the original input identities and licenses through the evidence custodian. Verify historical manifests, split isolation, source and gallery order and parity before proceeding. Use the original registered recipe and group joins. The EXP021A exception applies only to its recorded exploratory run; the EXP024A prospective amendment does not recreate the historical gallery. The EXP028A full-forward extraction record supplies no new extraction permission. The offline verifier performs no inference.

| Public source | Use |
| --- | --- |
| [Hodosh, Young and Hockenmaier](https://doi.org/10.1613/jair.3994) and [Rashtchian et al.](https://aclanthology.org/W10-0721/) | Flickr8k dataset and caption collection attribution. |
| [Lin et al.](https://arxiv.org/abs/1405.0312), [Chen et al.](https://arxiv.org/abs/1504.00325), [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) | COCO and its caption collection. Annotation terms are distinct from photo terms. |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Frozen text encoder family. |
| [Oquab et al.](https://arxiv.org/abs/2304.07193) | DINOv2 factors into the teacher and direct DINO image paths. |
| [Howard et al.](https://arxiv.org/abs/1905.02244) | MobileNetV3 architecture. Weight terms require separate review. |

Original explanatory prose by Hieu Phuoc Truong, TinyMind Research, is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party material and evidence files are outside this grant. [License scope](LICENSING.md)
