"""Check an authorized staging directory without loading any model."""
from hashlib import file_digest
import json
from pathlib import Path
import sys


def expected():
    for name, (_, digest) in json.loads(Path("assets.json").read_text()).items():
        yield name, digest
    for key in ("clip", "dinov2", "minilm"):
        for entry in json.loads(Path(f"manifests/{key}.json").read_text())["files"]:
            yield key + "/" + entry["path"], entry["sha256"]
    for name, item in json.loads(Path("manifests/flickr8k_files.json").read_text()).items():
        yield name, item["sha256"]
    yield "annotations_trainval2017.zip", json.loads(
        Path("manifests/008a_dataset.json").read_text())["archive_sha256"]


if __name__ == "__main__":
    for name, digest in expected():
        with (Path(sys.argv[1]) / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise SystemExit("Digest mismatch for " + name)
        print("OK", name)
