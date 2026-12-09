import numpy as np
import pytest

from src import evaluate
from src.member2_data import CLASS_NAMES
from src.separable_cnn import build_separable_cnn
from src.utils import digest, write_json


def test_metrics_and_confusions():
    labels = np.array([0, 0, 1, 6, 6, 6])
    scores = np.eye(10)[[0, 6, 1, 6, 0, 0]]
    m = evaluate.compute_metrics(labels, scores)
    assert m["samples"] == 6 and m["accuracy"] == pytest.approx(3 / 6)
    assert m["per_class"]["Trouser"]["f1"] == 1.0 and m["per_class"]["Bag"]["support"] == 0
    assert m["confusion_matrix"][6][0] == 2
    assert evaluate.top_confusions(m["confusion_matrix"], 1) == [("Shirt", "T-shirt/top", 2)]


def test_test_split_requires_lock(tmp_path):
    with pytest.raises(PermissionError):
        evaluate.evaluate_registry(tmp_path / "r.json", tmp_path / "out", split="test")


def test_checkpoint_checks_and_predict(tmp_path):
    model = build_separable_cnn()
    ckpt = tmp_path / "checkpoints/E02/x.keras"
    ckpt.parent.mkdir(parents=True)
    model.save(ckpt)
    meta = {"experiment_id": "E02", "run_id": "x", "model": "separable_cnn", "status": "completed",
            "mode": "official", "split": {"sha256": "s"}, "class_names": list(CLASS_NAMES),
            "input_shape": [28, 28, 1], "checkpoint": "checkpoints/E02/x.keras",
            "checkpoint_sha256": digest(ckpt)}
    meta_path = tmp_path / "runs/E02/x/metadata.json"
    meta_path.parent.mkdir(parents=True)
    write_json(meta_path, meta)
    loaded, _ = evaluate.load_checkpoint(meta_path, expected_split="s")
    images = np.random.default_rng(0).integers(0, 256, (5, 28, 28), dtype=np.uint8)
    scores = evaluate.predict(loaded, images, "separable_cnn", batch_size=2)
    assert scores.shape == (5, 10) and np.allclose(scores.sum(1), 1, atol=1e-5)
    with pytest.raises(ValueError, match="split"):
        evaluate.load_checkpoint(meta_path, expected_split="other")
    write_json(meta_path, {**meta, "checkpoint_sha256": "bad"})
    with pytest.raises(ValueError, match="checksum"):
        evaluate.load_checkpoint(meta_path, expected_split="s")
    registry = tmp_path / "registry.json"
    write_json(registry, {"E02": "runs/E02/x/metadata.json", "E01": None})
    assert evaluate.resolve_registry(registry) == {"E02": meta_path.resolve()}
