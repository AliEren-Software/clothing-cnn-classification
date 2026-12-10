"""Download the trained checkpoints from the GitHub release and write a model registry.

    python -m scripts.download_models                  # all ten models
    python -m scripts.download_models --models E04 E06 # only some

Each model is two release assets: <ID>.keras and <ID>_metadata.json. They are
saved in the layout load_checkpoint expects (relative to --output):

    checkpoints/<ID>/<run-id>.keras
    runs/<ID>/<run-id>/metadata.json

Every checkpoint is checked against the SHA-256 in its metadata, and
<output>/registry.json maps each downloaded ID to its metadata file. The demo
uses that registry by default.
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "AliEren-Software/clothing-cnn-classification"
TAG = "models-v1"
IDS = ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "A03", "A04"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, tempfile.NamedTemporaryFile(
            dir=target.parent, delete=False) as partial:
        shutil.copyfileobj(response, partial)
    Path(partial.name).replace(target)


def download(experiment, output, base_url):
    """Download one model; return the path of its metadata.json."""
    with tempfile.TemporaryDirectory() as tmp:
        meta_tmp = Path(tmp) / "metadata.json"
        fetch(f"{base_url}/{experiment}_metadata.json", meta_tmp)
        meta = json.loads(meta_tmp.read_text(encoding="utf-8"))
        if meta.get("experiment_id") != experiment:
            raise ValueError(f"{experiment}: metadata belongs to {meta.get('experiment_id')}")
        meta_path = output / "runs" / experiment / meta["run_id"] / "metadata.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(meta_tmp, meta_path)

    checkpoint = output / meta["checkpoint"]
    if checkpoint.is_file() and sha256(checkpoint) == meta["checkpoint_sha256"]:
        print(f"{experiment}: already present")
        return meta_path
    print(f"{experiment}: downloading {Path(meta['checkpoint']).name} ...", flush=True)
    fetch(f"{base_url}/{experiment}.keras", checkpoint)
    if sha256(checkpoint) != meta["checkpoint_sha256"]:
        checkpoint.unlink()
        raise ValueError(f"{experiment}: checksum mismatch, download removed")
    print(f"{experiment}: ok ({checkpoint.stat().st_size / 1e6:.1f} MB)")
    return meta_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=IDS, choices=IDS)
    parser.add_argument("--output", type=Path, default=ROOT / "models")
    parser.add_argument("--tag", default=TAG)
    args = parser.parse_args(argv)

    base_url = f"https://github.com/{REPOSITORY}/releases/download/{args.tag}"
    output = args.output.resolve()
    registry_path = output / "registry.json"
    registry = {e: None for e in IDS}
    if registry_path.is_file():
        registry.update(json.loads(registry_path.read_text(encoding="utf-8")))

    failed = []
    for experiment in args.models:
        try:
            meta_path = download(experiment, output, base_url)
            registry[experiment] = str(meta_path.relative_to(output))
        except Exception as exc:  # noqa: BLE001 - report and continue with the other models
            print(f"{experiment}: FAILED ({exc})", file=sys.stderr)
            failed.append(experiment)

    output.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    print(f"Registry written to {registry_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
