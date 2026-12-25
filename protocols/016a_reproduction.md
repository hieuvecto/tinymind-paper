> **Historical private record.** Commands and prerequisites below describe the original checkout. They cannot be assumed to run in this export. Use the [public Quick Start](../README.md#quick-start) and see [historical dependencies](../REFERENCES.md).

# Historical · Reproduce EXP016A

Use the original private [EXP006A](006a_reproduction.md) and [EXP008A](008a_reproduction.md) asset folders and verified numerical caches. The source asset folder must contain the historical `selected_private.json` and images under `images/`. COCO needs its historical selection and JPEGs. The DINOv2 directory must contain the exact files in `manifests/006a_model_manifest.json`. Checkpoint and private pixel/selection fingerprints are verified at runtime. Historical reconstruction instructions apply if private originals are unavailable and access is authorized. Do not use replacements.

Use Linux x86-64 with bubblewrap and unprivileged user and PID namespaces enabled. The student process reads its runtime libraries, approved JPEGs, MobileNet checkpoint and image head from explicit read-only mounts. It verifies it is in a different mount namespace and fails if any of three existing teacher assets can be read. No in-memory teacher arrays or gallery are passed into that process. Its raw-pixel gallery is ranked with the same projected MiniLM queries as the parent implementation.

The recorded Python packages are in [environment metadata](../results/016a_environment.json). In an existing compatible CPU environment, get the official MobileNet checkpoint by its exact URL and check the full digest. These setup commands are separate from offline execution.

**Historical command from the private checkout**

```text
mkdir -p "$assets"
curl -fL https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth \
  -o "$assets/mobilenet_v3_small-047dcff4.pth"
echo "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f  $assets/mobilenet_v3_small-047dcff4.pth" | sha256sum -c -
python -m pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu \
  'torchvision==0.23.0+cpu'
```

Run from the repository root. Set `source_cache`, `target_cache`, `source_assets`, `target_assets`, `dino` and `assets` to the local locations above and choose a permitted CPU core for `core` (the archived run used core 0). Use a fresh directory. Treat files under its `private` child as private because they contain fitted arrays and the projected teacher gallery.

**Historical command from the private checkout**

```text
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=
run=$(mktemp -d)
taskset -c "$core" python scripts/006a_offline.py -m pytest -q tests/test_016a_compact_encoder_distillation.py
taskset -c "$core" timeout 1800 python scripts/006a_offline.py experiments/016a_compact_encoder_distillation.py \
  --source-cache "$source_cache" --target-cache "$target_cache" \
  --source-assets "$source_assets" --target-assets "$target_assets" \
  --mobile "$assets/mobilenet_v3_small-047dcff4.pth" --dino "$dino" \
  --output "$run/results" --private "$run/private"
sha256sum -c manifests/016a_SHA256SUMS
```

The measured run used `${WORK}/.venv-002/bin/python`, the two `${WORK}/tinymind-exp008a/cache` numerical cache children, `${WORK}/cache/006a_assets` and `${WORK}/cache/008a_assets` and the DINOv2 model under `${WORK}/cache/006a_assets/models/dinov2`. The pinned torchvision wheel was installed into `${WORK}/exp016a/packages` and supplied through `PYTHONPATH`. Expose only dependency directories in `PYTHONPATH` because that path is mounted read-only for the worker. The controller used `${WORK}/exp016a/run` and `${WORK}/exp016a/private` as output destinations.

For numerical checks without caches or models, group `016a_groups.csv` by arm in original image order. Per arm, total the hits and divide by 1,000 for R@1. For each S-minus-reference contrast subtract the reference hit counts within image and divide by five. Draw a shared 10,000 × 200 array of image ordinals with `numpy.random.Generator(numpy.random.PCG64(161031)).integers(0, 200, size=(10000, 200))`. Compare the simple empirical mean of the 200 observed differences and the 2.5th and 97.5th percentiles of the bootstrapped means to `016a_screen.json`. Inference is conditional on the one reused gallery and fixed fits. Recompute ingestion percentiles separately from per-image timings. Timings, RSS and mount-namespace identifiers vary across hosts or runs.
