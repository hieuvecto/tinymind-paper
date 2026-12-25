> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · EXP008A reproduction

[Fixed protocol](008a_coco_transfer.md) was committed at `revision-withheld`. The evaluation replay starts with four verified numerical arrays from each domain, two text-free indices and the historical metric CSVs. It retrains only the three original Flickr8k neural predictors per seed, refits the closed-form maps and repeats COCO retrieval and adaptation. It does not need photos, captions, encoder packages or encoder weights.

## Historical · Offline numerical replay

Use the Python 3.12 and CPU Torch dependencies in the EXP007A setup (historical reference `007a_reproduction.md`). Then run from the repository root:

**Historical command from the private checkout**

```text
for manifest in manifests/SHA256SUMS manifests/0*_SHA256SUMS; do
  sha256sum -c "$manifest" --quiet || exit
done
run_dir=$(mktemp -d)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 BLIS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HOME="$run_dir/empty-hf" MPLCONFIGDIR="$run_dir/mpl" XDG_CACHE_HOME="$run_dir/xdg"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME"
python scripts/006a_offline.py -m pytest -q
python scripts/006a_offline.py experiments/008a_coco_transfer.py --output "$run_dir/replay"
python scripts/verify_008a_replay.py --reference results --replay "$run_dir/replay"
```

Before measuring COCO, the evaluator refits and compares all seven source methods for each of the three original seeds against EXP006A, EXP007A or EXP007B. It records quality, fitted parameter fingerprints and runtime. Comparisons use absolute tolerance `1e-12`; the replay verifier excludes timings and peak memory.

## Historical · Rebuild the numerical cache

To regenerate, first obtain the exact local EXP006A models and private selection using the [EXP006A reproduction instructions](006a_reproduction.md). Set `flickr` to that asset directory (with `selected_private.json`) and `minilm` to the verified historical MiniLM directory. COCO use is governed by COCO's [terms](https://cocodataset.org/dataset/termsofuse.htm). The COCO Consortium licenses annotations under CC BY 4.0. Photos use individual Flickr licenses listed in the official metadata and the text-free per-photo index (historical reference `../cache/008a/008a_index.json`). Keep photos and source captions private.

**Historical command from the private checkout**

```text
run_dir=$(mktemp -d)
assets="$run_dir/assets"
mkdir -p "$assets/provenance"
official='https://images.cocodataset.org/annotations/annotations_trainval2017.zip'
snapshot='https://web.archive.org/web/20200131050111id_/http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
source="$official"
if ! curl --fail --silent --show-error --location --max-time 300 --max-filesize 252907541 \
     "$source" -o "$assets/annotations_trainval2017.zip"; then
  source="$snapshot"
  curl --fail --silent --show-error --location --max-time 300 --max-filesize 252907541 \
    "$source" -o "$assets/annotations_trainval2017.zip"
fi
printf '%s\n' "$source" > "$assets/provenance/archive_source_url.txt"
printf '%s  %s\n' 113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268 \
  "$assets/annotations_trainval2017.zip" | sha256sum -c -
curl -fLsS https://cocodataset.org/dataset/download.htm -o "$assets/provenance/coco-download.html"
curl -fLsS https://cocodataset.org/dataset/termsofuse.htm -o "$assets/provenance/terms.html"
curl -fLsS https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/coco.txt \
  -o "$assets/provenance/tfds-coco-checksums.txt"
python scripts/008a_prepare_coco.py --assets "$assets" --flickr "$flickr" --output "$run_dir/inputs"
python scripts/006a_offline.py scripts/008a_encode.py --assets "$assets" --flickr "$flickr" \
  --minilm "$minilm" --inputs "$run_dir/inputs" --output "$run_dir/cache"
cp "$run_dir/inputs/008a_index.json" "$run_dir/cache/"
```

The archived copy is the exact official ZIP, accepted only after checksum verification. The [dataset manifest](../manifests/008a_dataset.json) records both original caption member checksums. The selection script verifies Flickr8k source keys against the previous manifest, then downloads only the eligible candidate images from official URLs. The encoder workers individually verify the original model files and send no network requests. The regenerated index and encoder output can be checked against the archived numerical cache. To evaluate new cache generation without editing historical or recorded data, use a fresh project copy with its corresponding newly generated dataset manifest.

## Historical · Reading the measurements

- Source replay quality (historical reference `../results/008a_source_metrics.csv`) and fit costs (historical reference `../results/008a_source_fit_cost.csv`) distinguish original upstream encoder compute from map/PCA refits and source predictor training on the old cache.
- COCO per-seed rows (historical reference `../results/008a_metrics.csv`) identify source seeds and target seeds. Rows with zero paired COCO examples are frozen zero-shot conditions. The lambda-zero control uses the same source PCA as regularized adaptation and learns only its map on newly paired COCO images. The target-fit PCA control gives its actual rank-valid dimension for each seed and pair budget.
- Aggregates (historical reference `../results/008a_aggregate.csv`) and decisions (historical reference `../results/008a_screen.json`) use the same image-cluster bootstrap draws for paired effects. Median rank is the median first relevant item per run. The aggregate averages these medians across seeds. Retention is the ratio to the corresponding archived-scale Flickr8k Recall@1, with equal gallery sizes and recorded choice of seed.
- Cost (historical reference `../results/008a_cost.json`) reports new encoder wall/RSS, incremental evaluation time, predictor fits, cache reads and storage. Shared projection times appear on multiple method rows, and should be counted once per source seed.
