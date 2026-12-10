import hashlib
import json

import pytest

from scripts import download_models as dm


def make_release(folder, experiment="E04", corrupt=False):
    payload = b"fake keras bytes"
    meta = {"experiment_id": experiment, "run_id": "20260101T000000Z-abc",
            "checkpoint": f"checkpoints/{experiment}/20260101T000000Z-abc.keras",
            "checkpoint_sha256": hashlib.sha256(payload).hexdigest()}
    (folder / f"{experiment}_metadata.json").write_text(json.dumps(meta))
    (folder / f"{experiment}.keras").write_bytes(b"broken" if corrupt else payload)
    return meta


def test_download_places_files_in_checkpoint_layout(tmp_path):
    release, out = tmp_path / "release", tmp_path / "models"
    release.mkdir()
    meta = make_release(release)
    meta_path = dm.download("E04", out, release.as_uri())
    assert meta_path == out / "runs/E04" / meta["run_id"] / "metadata.json"
    assert meta_path.parents[3] == out and (out / meta["checkpoint"]).is_file()
    assert dm.download("E04", out, release.as_uri()) == meta_path  # second call: already present


def test_checksum_mismatch_removes_download(tmp_path):
    release, out = tmp_path / "release", tmp_path / "models"
    release.mkdir()
    meta = make_release(release, corrupt=True)
    with pytest.raises(ValueError, match="checksum"):
        dm.download("E04", out, release.as_uri())
    assert not (out / meta["checkpoint"]).exists()
