"""CPU image ingestion worker with an OS-enforced student read allowlist."""
import errno
import json
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import perf_counter

CHECKPOINT = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"


def deny_probes(paths):
    result = {}
    for label, path in paths.items():
        try:
            with open(path, "rb") as stream:
                stream.read(1)
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.EACCES, errno.EPERM):
                raise
            result[label] = error.errno
        else:
            raise RuntimeError(f"Student unexpectedly read {label}")
    return result


def rgb(path):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def torch_cpu():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return torch


def mobile(path):
    import torch
    import torchvision
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    if torch.__version__ != "2.8.0+cpu" or torchvision.__version__ != "0.23.0+cpu":
        raise RuntimeError("Pinned MobileNet runtime versions required")
    model = mobilenet_v3_small(weights=None)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del model.classifier
    model.eval().requires_grad_(False)
    transform = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()

    def embed(image):
        values = model.features(transform(image).unsqueeze(0))
        return model.avgpool(values).flatten(1)[0].numpy()

    return model, embed, str(transform).encode()


def dino(path):
    from transformers import AutoImageProcessor, AutoModel

    model = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True)
    model.eval().requires_grad_(False)
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True, use_fast=False)

    def embed(image):
        inputs = processor(images=[image], return_tensors="pt")
        return model(**inputs).last_hidden_state[0, 0].numpy()

    return model, embed, (path / "preprocessor_config.json").read_bytes()


def worker(config):
    mode, images = config["mode"], config["images"]
    start = perf_counter()
    isolation = {}
    if mode == "S":
        isolation["mount_namespace"] = os.readlink("/proc/self/ns/mnt")
        if isolation["mount_namespace"] == config["parent_mount_namespace"]:
            raise RuntimeError("Student worker shares the parent filesystem namespace")
        isolation["denied_reads"] = deny_probes(config["probes"])

    import numpy as np

    torch = torch_cpu()
    path = Path(config["checkpoint"])
    model, embed, preprocess = (mobile if mode == "S" else dino)(path)
    with np.load(config["head"], allow_pickle=False) as arrays:
        mean, weights, bias = (arrays[key] for key in ("mean", "weights", "bias"))
    memory_bytes = sum(value.numel() * value.element_size() for value in model.state_dict().values())
    deployment = {"backbone_state_bytes": memory_bytes,
                  "head_bytes": mean.nbytes + weights.nbytes + bias.nbytes,
                  "preprocessing_metadata_bytes": len(preprocess)}
    print(json.dumps({"cold_load_seconds": perf_counter() - start, "deployment": deployment,
                      "preprocessing": preprocess.decode(), "isolation": isolation}), flush=True)

    for request in sys.stdin:
        if request.strip() == "stop":
            break
        times, vectors = [], []
        with torch.inference_mode():
            for image in images:
                tick = perf_counter()
                values = embed(rgb(image)).astype(np.float64)
                if mode == "S":
                    values = unit1(values)
                result = unit1((values - mean) @ weights + bias)
                times.append(perf_counter() - tick)
                vectors.append(result)
        print(json.dumps({"seconds": times, "vectors": np.array(vectors).tolist(),
                          "rss_kib": getrusage(RUSAGE_SELF).ru_maxrss}), flush=True)


def unit1(values):
    import numpy as np

    norm = np.linalg.norm(values)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Invalid image vector")
    return values / norm


if __name__ == "__main__":
    worker(json.loads(sys.stdin.readline()))
