import hashlib
import io
import json
import zipfile

from scripts import prepare_models as pm


def add_run(archive, prefix, experiment, run_id, payload=b"weights", sha=None):
    meta = {"experiment_id": experiment, "run_id": run_id, "status": "completed", "mode": "official",
            "checkpoint": f"checkpoints/{experiment}/{run_id}.keras",
            "checkpoint_sha256": sha or hashlib.sha256(payload).hexdigest()}
    archive.writestr(f"{prefix}runs/{experiment}/{run_id}/metadata.json", json.dumps(meta))
    archive.writestr(f"{prefix}{meta['checkpoint']}", payload)
    return meta


def test_extracts_models_from_outer_and_nested_zips(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        add_run(z, "member2/", "E06", "20260101T000000Z-b")
    with zipfile.ZipFile(tmp_path / "ClothingCNN.zip", "w") as z:
        add_run(z, "ClothingCNN/member3/", "E08", "20260101T000000Z-a")
        add_run(z, "ClothingCNN/member3/", "E08", "20260102T000000Z-c", b"newer")  # latest run wins
        add_run(z, "ClothingCNN/x/", "E01", "20260101T000000Z-d", sha="0" * 64)  # bad checksum
        z.writestr("ClothingCNN/member2_models.zip", inner.getvalue())

    registry = json.loads(pm.prepare(tmp_path, log=lambda *_: None).read_text())
    assert registry["E08"] == "extracted/runs/E08/20260102T000000Z-c/metadata.json"
    assert registry["E06"] and registry["E01"] is None and registry["E04"] is None
    meta_path = tmp_path / registry["E08"]
    checkpoint = meta_path.parents[3] / json.loads(meta_path.read_text())["checkpoint"]
    assert checkpoint.read_bytes() == b"newer"
    assert not list((tmp_path / "extracted").glob("checkpoints/E01/*.keras"))


def test_missing_zip_is_reported(tmp_path):
    try:
        pm.prepare(tmp_path, log=lambda *_: None)
    except FileNotFoundError as exc:
        assert "all models" in str(exc) or ".zip" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")
