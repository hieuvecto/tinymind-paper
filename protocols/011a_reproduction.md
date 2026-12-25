> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · EXP011A model-free replay and cold run

The [locked protocol](011a_final_evaluation.md) was committed at `revision-withheld`. Start with the published EXP011A numerical cache and the exact EXP010A primary fitted artifact. The replay reads the new text-free COCO index and verifies hashes, the two intervention reports, historical image disjointness and numerical dimensions. The isolated teacher array contains only the 256 train images. Use the CPU packages already listed in EXP007A (historical reference `007a_reproduction.md`).

**Historical command from the private checkout**

```text
for m in manifests/SHA256SUMS manifests/0*_SHA256SUMS; do
  sha256sum -c "$m" --quiet || exit
done
run_dir=$(mktemp -d)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 BLIS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HOME="$run_dir/empty-hf" MPLCONFIGDIR="$run_dir/mpl" XDG_CACHE_HOME="$run_dir/xdg"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME"
python scripts/006a_offline.py -m pytest -q
python scripts/006a_offline.py experiments/011a_final_evaluation.py --output "$run_dir/replay"
python scripts/verify_011a_replay.py --reference results --replay "$run_dir/replay"
```

The verifier omits measurements of elapsed time and peak memory from numerical comparisons. The warm table includes one discarded warmup and five measured calls per method on preloaded arrays. Each call projects and scores all 4,000 caption/quadrant queries and separately sorts each 200-image gallery. Frozen retrieval loads its own historical fit. The timed raw and compressed adapted variants fix seed 111111 and verify all rank positions against the primary evaluation before measuring repeats.

## Historical · Rebuild the local image selection and encoded cache

Prepare the verified local histories with [EXP008A's reconstruction commands](008a_reproduction.md) and [EXP006A's asset instructions](006a_reproduction.md). Use the exact local EXP008A archive and historic private selection under `previous`, the local EXP006A Flickr8k selection and encoders under `flickr`, and the fixed MiniLM checkpoint directory under `minilm`. The raw photos, source captions and model weights stay outside Git.

**Historical command from the private checkout**

```text
run_dir=$(mktemp -d)
assets="$run_dir/011a_assets"
python scripts/011a_select.py --assets "$assets" --previous "$previous" \
  --flickr "$flickr" --output "$run_dir/inputs"
python scripts/006a_offline.py scripts/011a_encode.py --assets "$assets" --flickr "$flickr" \
  --minilm "$minilm" --inputs "$run_dir/inputs" --output "$run_dir/encoded"
```

A regeneration can use a fresh Git export with its own dataset manifest and matching index/cache copied into it. The committed numbers are reproduced using the archived array bytes. Runtime fields in the dataset manifest differ on regeneration. To isolate cold accounting on a newly generated run, create the numerical evaluation directory, then run `scripts/011a_resource_summary.py` with its corresponding cache and results paths. Supply `--assets` and `--weights` when the encoding record includes one combined DINOv2 train/val crop time, to measure a val-only JPEG check and crop. It does not run model inference. The full CPU wall includes process initialization, historical model verification, private rows validation, preprocessing, encoder calls, cache output and evaluation. The val-only stage sum in the resource summary compares deployment work from existing local JPEGs and caption text. It excludes train views, unmasked CLIP references and cache disk overhead. Worker RSS is process peak memory, measured independently from fitted-array bytes.
