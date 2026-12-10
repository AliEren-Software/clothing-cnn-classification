"""Register local trained models or extract them from ZIP files in "all models".

    python -m scripts.prepare_models

Put the team's model archive (for example ClothingCNN-....zip) into the
repository folder "all models/" and run this script, or just start the demo:
it runs this step automatically when needed.

The script looks inside every .zip in that folder (and inside ZIP files nested
in it) for run records runs/<ID>/<run-id>/metadata.json and the checkpoint each
one names. Every checkpoint is checked against the SHA-256 in its metadata and
then extracted in the layout load_checkpoint expects:

    all models/extracted/checkpoints/<ID>/<run-id>.keras
    all models/extracted/runs/<ID>/<run-id>/metadata.json

"all models/registry.json" maps each experiment ID to its metadata file; the
demo uses it by default. If one ID has several valid runs, the latest is used.
"""
import errno
import hashlib
import io
import json
import shutil
import sys
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "all models"
IDS = ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "A03", "A04"]


def _runs(archive, depth=0):
    """Yield (archive, metadata member name, metadata dict) for every run record, nested ZIPs included."""
    for name in archive.namelist():
        path = PurePosixPath(name)
        if (path.name == "metadata.json" and len(path.parts) >= 4
                and path.parts[-4] == "runs" and path.parts[-3] in IDS):
            try:
                meta = json.loads(archive.read(name))
            except (ValueError, KeyError):
                continue
            if (meta.get("experiment_id") == path.parts[-3] and meta.get("status") == "completed"
                    and meta.get("mode") == "official" and meta.get("checkpoint")):
                yield archive, name, meta
        elif path.suffix.lower() == ".zip" and depth < 2:
            try:
                inner = zipfile.ZipFile(io.BytesIO(archive.read(name)))
            except zipfile.BadZipFile:
                continue
            yield from _runs(inner, depth + 1)


def _checkpoint_member(archive, meta_name, meta):
    """Name of the checkpoint inside the archive: <run root>/<meta['checkpoint']>."""
    root = PurePosixPath(meta_name).parents[3]
    member = str(root / meta["checkpoint"]) if str(root) != "." else meta["checkpoint"]
    return member if member in archive.NameToInfo else None


def _extract_repository(archive_path, models_dir, log):
    """Extract and validate the named repository archive without overwriting existing files."""
    log(f"Extracting {archive_path.name} ...")
    with tempfile.TemporaryDirectory(prefix=".model-repository-", dir=models_dir) as temp:
        staging = Path(temp)
        with zipfile.ZipFile(archive_path) as archive:
            for entry in archive.infolist():
                path = PurePosixPath(entry.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in entry.filename:
                    raise ValueError(f"Unsafe archive path: {entry.filename}")
                if not path.parts or path.parts[0] == "__MACOSX":
                    continue
                if path.parts[0] != "model_repository":
                    raise ValueError(f"Unexpected archive path: {entry.filename}")
                if stat.S_ISLNK(entry.external_attr >> 16):
                    raise ValueError(f"Archive symlink is not allowed: {entry.filename}")
                if any(part == ".DS_Store" or part.startswith("._") for part in path.parts):
                    continue
                target = staging.joinpath(*path.parts)
                if entry.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(entry) as source, target.open("xb") as sink:
                        shutil.copyfileobj(source, sink)
        prepare(staging, log=log)  # Verify checkpoints before publishing the extracted directory.
        source = staging / "model_repository"
        destination = models_dir / "model_repository"
        try:
            source.rename(destination)
        except OSError as exc:
            if not isinstance(exc, PermissionError) and exc.errno != errno.EXDEV:
                raise
            # Windows file watchers can hold an extracted directory open.
            # Create the destination exclusively so we never overwrite existing data.
            destination.mkdir()
            try:
                shutil.copytree(source, destination, dirs_exist_ok=True)
            except BaseException:
                shutil.rmtree(destination, ignore_errors=True)
                raise


def prepare(models_dir=MODELS_DIR, log=print):
    """Register verified models from the repository, or extract them from ZIP files."""
    models_dir = Path(models_dir)
    repository = models_dir / "model_repository"
    repository_zip = models_dir / "model_repository.zip"
    if not repository.exists() and repository_zip.is_file():
        _extract_repository(repository_zip, models_dir, log)
    if repository.is_dir():
        registry = {e: None for e in IDS}
        for path in sorted(repository.glob("*/runs/*/*/metadata.json")):
            meta = json.loads(path.read_text(encoding="utf-8"))
            experiment = meta.get("experiment_id")
            model_root = path.parents[3]
            checkpoint = (model_root / meta.get("checkpoint", "")).resolve()
            if (experiment not in registry or meta.get("status") != "completed"
                    or meta.get("mode") != "official" or not checkpoint.is_relative_to(model_root.resolve())
                    or not checkpoint.is_file()):
                continue
            digest = hashlib.sha256()
            with checkpoint.open("rb") as source:
                for block in iter(lambda: source.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != meta.get("checkpoint_sha256"):
                log(f"{experiment}: checksum mismatch, skipped")
                continue
            registry[experiment] = path.relative_to(models_dir).as_posix()
        if not any(registry.values()):
            raise ValueError(f"No valid models found in {repository}")
        registry_path = models_dir / "registry.json"
        registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
        log(f"Registry written to {registry_path}")
        return registry_path
    zips = sorted(models_dir.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f'No .zip file in "{models_dir}". Put the model archive there first.')

    best = {}  # experiment -> (run_id, archive, meta_name, checkpoint_name, meta)
    for zip_path in zips:
        log(f"Reading {zip_path.name} ...")
        for archive, meta_name, meta in _runs(zipfile.ZipFile(zip_path)):
            checkpoint = _checkpoint_member(archive, meta_name, meta)
            experiment = meta["experiment_id"]
            if checkpoint and (experiment not in best or meta["run_id"] > best[experiment][0]):
                best[experiment] = (meta["run_id"], archive, meta_name, checkpoint, meta)

    output = models_dir / "extracted"
    registry = {e: None for e in IDS}
    for experiment in IDS:
        if experiment not in best:
            log(f"{experiment}: not found")
            continue
        _, archive, meta_name, checkpoint_name, meta = best[experiment]
        target = output / meta["checkpoint"]
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with archive.open(checkpoint_name) as source, open(target, "wb") as sink:
            for block in iter(lambda: source.read(1 << 20), b""):
                digest.update(block)
                sink.write(block)
        if digest.hexdigest() != meta["checkpoint_sha256"]:
            target.unlink()
            log(f"{experiment}: checksum mismatch, skipped")
            continue
        meta_path = output / "runs" / experiment / meta["run_id"] / "metadata.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_bytes(archive.read(meta_name))
        registry[experiment] = meta_path.relative_to(models_dir).as_posix()
        log(f"{experiment}: ok ({target.stat().st_size / 1e6:.1f} MB)")

    registry_path = models_dir / "registry.json"
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    log(f"Registry written to {registry_path}")
    return registry_path


def clean(models_dir=MODELS_DIR):
    """Remove extracted files and the registry (the ZIP files stay)."""
    shutil.rmtree(Path(models_dir) / "extracted", ignore_errors=True)
    (Path(models_dir) / "registry.json").unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        path = prepare()
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
    found = [e for e, p in json.loads(path.read_text(encoding="utf-8")).items() if p]
    sys.exit(0 if found else 1)
