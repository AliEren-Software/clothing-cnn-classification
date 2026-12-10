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
        add_run(z, "Ali_Eren_Uysal/", "E06", "20260101T000000Z-b")
    with zipfile.ZipFile(tmp_path / "ClothingCNN.zip", "w") as z:
        add_run(z, "ClothingCNN/Eda_Ozbey/", "E08", "20260101T000000Z-a")
        add_run(z, "ClothingCNN/Eda_Ozbey/", "E08", "20260102T000000Z-c", b"newer")  # latest run wins
        add_run(z, "ClothingCNN/x/", "E01", "20260101T000000Z-d", sha="0" * 64)  # bad checksum
        z.writestr("ClothingCNN/Ali_Eren_Uysal_models.zip", inner.getvalue())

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


def test_prepare_uses_model_repository_without_zip(tmp_path):
    root = tmp_path / 'model_repository' / 'mobilenet_v2'
    root.mkdir(parents=True)
    payload = b'weights'
    metadata = {'experiment_id': 'E04', 'run_id': 'run1', 'status': 'completed',
                'mode': 'official', 'checkpoint': 'checkpoints/E04/run1.keras',
                'checkpoint_sha256': hashlib.sha256(payload).hexdigest()}
    checkpoint = root / metadata['checkpoint']
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(payload)
    record = root / 'runs/E04/run1/metadata.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(metadata))
    registry = json.loads(pm.prepare(tmp_path, log=lambda *_: None).read_text())
    assert registry['E04'] == 'model_repository/mobilenet_v2/runs/E04/run1/metadata.json'
    assert registry['E01'] is None


def test_extracts_model_repository_zip_with_architecture_layout(tmp_path):
    with zipfile.ZipFile(tmp_path / 'model_repository.zip', 'w') as archive:
        add_run(archive, 'model_repository/mobilenet_v2/', 'E04', 'run1')
        archive.writestr('model_repository/reports/results.txt', 'report')
        archive.writestr('__MACOSX/._model_repository', 'mac metadata')
    registry = json.loads(pm.prepare(tmp_path, log=lambda *_: None).read_text())
    assert registry['E04'] == 'model_repository/mobilenet_v2/runs/E04/run1/metadata.json'
    assert (tmp_path / 'model_repository/reports/results.txt').read_text() == 'report'
    assert not (tmp_path / '__MACOSX').exists()


def test_rejects_unsafe_paths_in_model_repository_zip(tmp_path):
    import pytest
    with zipfile.ZipFile(tmp_path / 'model_repository.zip', 'w') as archive:
        archive.writestr('model_repository/../../escape', 'bad')
    with pytest.raises(ValueError):
        pm.prepare(tmp_path, log=lambda *_: None)
    assert not (tmp_path.parent / 'escape').exists()
    assert not (tmp_path / 'model_repository').exists()


def test_repository_preparation_when_windows_blocks_directory_rename(tmp_path, monkeypatch):
    from pathlib import Path
    with zipfile.ZipFile(tmp_path / 'model_repository.zip', 'w') as archive:
        add_run(archive, 'model_repository/mobilenet_v2/', 'E04', 'run1')

    def deny_rename(self, target):
        raise PermissionError(13, 'Access denied', str(self))

    monkeypatch.setattr(Path, 'rename', deny_rename)
    registry = json.loads(pm.prepare(tmp_path, log=lambda *_: None).read_text())
    assert (tmp_path / registry['E04']).is_file()
    assert (tmp_path / 'model_repository/mobilenet_v2/checkpoints/E04/run1.keras').read_bytes() == b'weights'
