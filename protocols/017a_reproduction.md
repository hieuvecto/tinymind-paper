> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · Reproduce EXP017A

Use the PR tree with full Git history. For exact stage ordering check out the implementation commit for selection, then the ledger commit for evaluation. The scoring command expects a clean tracked checkout that includes the committed ledger. Use fresh scratch directories. Never replace an archived selection or score a different gallery against the original decision.

Follow [EXP016C acquisition](016c_reproduction.md) and [EXP016D setup](016d_reproduction.md) for the authorized inputs and pinned runtime. This run reused private historical data and caches. Restore the original absolute paths for EXP016C's path-sensitive selection hash. Required arrays are the three verified EXP016C additions and EXP016D Large additions in ascending union index order. See the model manifest (historical reference `../manifests/006a_model_manifest.json`), input checks (historical reference `../results/017a_inputs.json`) and [runtime versions](../results/017a_environment.json). No weight downloads or new historical training runs are part of this reproduction. Only selection needs network access. The official COCO caption archive and individual photo license records remain subject to their upstream terms. Pseudonyms do not guarantee anonymity. Do not redistribute the private inputs.

The original host used these shell settings and paths. Set up the private RAM-backed directory behind the v link in advance, or replace it with an empty private directory on a suitable volume. Keep the historical symlinks intact.

**Historical command from the private checkout**

```text
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=
export PYTHONPATH=${WORK}/exp016a/packages
export PATH=${WORK}/.venv-002/bin:$PATH
w=${WORK}/exp017a
c=${WORK}/exp016c/volatile
d=${WORK}/exp016d/volatile
f=${WORK}/cache/006a_assets
t=${WORK}/cache/008a_assets
cache=${WORK}/tinymind-exp008a/cache
taskset -c 0 python scripts/006a_offline.py -m pytest -q tests/test_017a_independent_direct.py
taskset -c 0 python scripts/017a_select.py --archive "$t/annotations_trainval2017.zip" --flickr "$f" --selection "$c/selection.json" --assets "$w/v/gallery" --output "$w/selection"
cmp "$w/selection/017a_index.json" manifests/017a_index.json
sha256sum -c manifests/017a_FROZEN_SHA256SUMS
taskset -c 0 python scripts/006a_offline.py experiments/017a_independent_direct.py \
  --source-cache "$cache/006a" --target-cache "$cache/008a" --source-assets "$f" --target-assets "$t" \
  --mobile ${WORK}/exp016a/assets/mobilenet_v3_small-047dcff4.pth \
  --large "$d/mobilenet_v3_large-8738ca79.pth" --dino "$f/models/dinov2" \
  --minilm ${WORK}/cache/002/assets/all-MiniLM-L6-v2 --selection "$c/selection.json" \
  --selection-summary results/016c_selection.json --feature-cache "$c/fits" \
  --large-cache "$d/fits/large_additions.npy" --assets "$w/v/gallery" --output "$w/run"
```

For the comparison above use the frozen checkout after acquisition. Inspect any rejection differences, particularly network failures. The private mapping and each JPEG and RGB digest must match before evaluation. Timing, RSS and host details can vary. Compute the numerical checks below against the archived tree, or in a disposable copy with the new results in place of the original 017a result files. The complete checksums refer to archived files only.

**Historical command from the private checkout**

```text
python scripts/017a_archive.py
MPLBACKEND=Agg MPLCONFIGDIR="$w/mpl" XDG_CACHE_HOME="$w/xdg" python scripts/017a_archive.py "$w/retrieval.png"
sha256sum -c manifests/017a_SHA256SUMS
```

The verifier checks recorded parity flags, grouped top-one counts, paired intervals, decision, deployment totals and balanced timings. It cannot authenticate the underlying pixels or reconstruct full ranks from hit counts. Recomputing those requires the authorized offline workflow above.
