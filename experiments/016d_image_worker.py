"""Matched teacher and student JPEG ingestion for EXP016D."""
import json
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
import sys
from time import perf_counter

W = run_path(str(Path(__file__).with_name("016a_image_worker.py")))
LARGE_HASH = "8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04"


def large(path):
    import torch
    import torchvision
    from torchvision.models import MobileNet_V3_Large_Weights, MobileNet_V3_Small_Weights, mobilenet_v3_large

    if torch.__version__ != "2.8.0+cpu" or torchvision.__version__ != "0.23.0+cpu":
        raise RuntimeError("Pinned MobileNet runtime required")
    small_transform = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    large_transform = MobileNet_V3_Large_Weights.IMAGENET1K_V1.transforms()
    keys = ("resize_size", "crop_size", "mean", "std", "interpolation", "antialias")
    if any(getattr(small_transform, k) != getattr(large_transform, k) for k in keys):
        raise ValueError("Large and Small V1 preprocessing differ")
    model = mobilenet_v3_large(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    del model.classifier
    model.eval().requires_grad_(False)

    def embed(image):
        return model.avgpool(model.features(small_transform(image).unsqueeze(0))).flatten(1)[0].numpy()

    return model, embed, str(small_transform).encode()


def work(config):
    started = perf_counter()
    import numpy as np

    mode = config["arm"]
    student = mode != "T"
    isolation = {}
    if student:
        current = os.readlink("/proc/self/ns/mnt")
        if current == config["parent_mount_namespace"]:
            raise RuntimeError("Student shares the controller mount namespace")
        isolation = {"mount_namespace": current, "denied_reads": W["deny_probes"](config["probes"])}
    torch = W["torch_cpu"]()
    model, encode, preprocessing = {"T": W["dino"], "Small": W["mobile"], "Large": large}[mode](
        Path(config["checkpoint"]))
    with np.load(config["head"], allow_pickle=False) as saved:
        mean, weights, bias = (saved[name] for name in ("mean", "weights", "bias"))
    size = {"backbone_state_bytes": sum(v.numel()*v.element_size() for v in model.state_dict().values()),
            "head_bytes": mean.nbytes + weights.nbytes + bias.nbytes,
            "preprocessing_metadata_bytes": len(preprocessing)}
    print(json.dumps({"cold_load_seconds": perf_counter()-started, "deployment": size,
                      "deployment_bytes": sum(size.values()), "isolation": isolation,
                      "feature_width": int(mean.size), "preprocessing": preprocessing.decode()}), flush=True)
    normalize = W["unit1"]
    for request in sys.stdin:
        if request.strip() == "stop":
            break
        seconds, vectors = [], []
        with torch.inference_mode():
            for path in config["images"]:
                tick = perf_counter()
                vector = encode(W["rgb"](path)).astype(np.float64)
                if student:
                    vector = normalize(vector)
                output = normalize((vector-mean) @ weights + bias)
                seconds.append(perf_counter()-tick)
                vectors.append(output)
        print(json.dumps({"seconds": seconds, "vectors": np.asarray(vectors, dtype=np.float64).tolist(),
                          "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss}), flush=True)


if __name__ == "__main__":
    work(json.loads(sys.stdin.readline()))
