"""Isolated raw JPEG ingestion for EXP016B's tuned GELU student."""
import json
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from runpy import run_path
import sys
from time import perf_counter


def worker(config):
    started = perf_counter()
    directory = Path(__file__).parent
    if os.readlink("/proc/self/ns/mnt") == config["parent_mount_namespace"]:
        raise RuntimeError("Student worker shares the parent filesystem namespace")
    old = run_path(str(directory / "016a_image_worker.py"))
    denied = old["deny_probes"](config["probes"])
    model_code = run_path(str(directory / "016b_mobilenet_model.py"))
    torch = old["torch_cpu"]()
    torch.use_deterministic_algorithms(True)
    base, _, transform, preprocessing = model_code["load_base"](Path(config["checkpoint"]))
    student = model_code["Student"](base.features[12], config["seed"], True, True)
    student.load_state_dict(torch.load(config["state"], map_location="cpu", weights_only=True), strict=True)
    prefix = base.features[:12]
    counts = {"backbone_state_bytes": sum(v.numel() * v.element_size() for part in (prefix, student.block)
                                         for v in part.state_dict().values()),
              "head_bytes": sum(v.numel() * v.element_size() for v in student.head.state_dict().values()),
              "preprocessing_metadata_bytes": len(preprocessing)}
    print(json.dumps({"cold_load_seconds": perf_counter() - started, "deployment": counts,
                      "isolation": {"mount_namespace": os.readlink("/proc/self/ns/mnt"), "denied_reads": denied}}),
          flush=True)
    for request in sys.stdin:
        if request.strip() == "stop":
            break
        times, output = [], []
        with torch.inference_mode():
            for path in config["images"]:
                tick = perf_counter()
                pixels = transform(old["rgb"](path)).unsqueeze(0)
                output.append(student(prefix(pixels))[0].tolist())
                times.append(perf_counter() - tick)
        print(json.dumps({"seconds": times, "vectors": output,
                          "rss_kib": getrusage(RUSAGE_SELF).ru_maxrss}), flush=True)


if __name__ == "__main__":
    worker(json.loads(sys.stdin.readline()))
