import numpy as np
import pytest
import tensorflow as tf
from sklearn.metrics import f1_score

from src.callbacks import BestValidation, MacroF1
from src.member2_data import checked_dataset, read_split, validate_distribution
from src.separable_cnn import build_separable_cnn
from src.training import load_config, load_parent, run_experiment
from src.utils import digest, read_json, write_json


def test_configs():
    base = load_config("E02")
    assert (base["epochs"], base["batch_size"], base["learning_rate"]) == (15, 64, 1e-3)
    assert load_config("A03")["filters"] == [32, 64, 128]
    assert load_config("A04")["dropout"] == 0
    tuned = load_config("E06")
    assert (tuned["epochs"], tuned["batch_size"], tuned["learning_rate"]) == (10, 32, 1e-5)
    assert load_config("E05", epochs=2)["epochs"] == 2
    with pytest.raises(ValueError):
        load_config("E02", batch_size=0)


def test_macro_f1_across_unequal_batches():
    truth = [0, 2, 2, 0, 1, 2, 1]
    pred = [1, 2, 1, 0, 1, 1, 0]
    metric = MacroF1()
    for batch in (slice(0, 2), slice(2, None)):
        metric.update_state(tf.constant(truth[batch]), tf.one_hot(pred[batch], 10))
    expected = f1_score(truth, pred, average="macro", labels=range(10), zero_division=0)
    assert float(metric.result()) == pytest.approx(expected)
    metric.reset_state()
    assert float(metric.result()) == 0.


def test_checkpoint_tie_break_and_patience(tmp_path):
    model = build_separable_cnn()
    path = tmp_path / "best.keras"
    selector = BestValidation(path, patience=3)
    selector.set_model(model)
    for epoch, (f1, loss) in enumerate([(0.3, 1.), (0.4, 1.), (0.4, 0.8),
                                        (0.39, 0.1), (0.4, 0.9)]):
        model.get_layer("classes").bias.assign(tf.fill([10], float(epoch)))
        selector.on_epoch_end(epoch, {"val_macro_f1": f1, "val_loss": loss})
        assert bool(getattr(model, "stop_training", False)) == (epoch == 4)
    assert selector.best_epoch == 3
    selector.on_train_end()
    np.testing.assert_array_equal(model.get_layer("classes").bias.numpy(), np.full(10, 2.))


def test_missing_manifest_marks_official_incomplete(tmp_path):
    with pytest.raises(FileNotFoundError, match="approved manifest"):
        run_experiment("E02", output=tmp_path, manifest=tmp_path / "missing.json")
    meta = read_json(next(tmp_path.glob("runs/E02/*/metadata.json")))
    assert meta["status"] == "incomplete" and meta["mode"] == "official"
    assert "FileNotFoundError" in meta["failure_reason"]


def test_development_artifacts_and_persistence(tmp_path):
    active, drive = tmp_path / "active", tmp_path / "drive"
    path = run_experiment("E02", development=True, output=active, persist=drive)
    assert path.is_relative_to(active / "development")
    expected = {"config.json", "metadata.json", "history.csv", "history.json", "summary.json",
                "model_summary.txt", "training_curves.png", "trainable_layers.json", "tensorboard"}
    assert expected <= {p.name for p in path.parent.iterdir()}
    meta = read_json(path)
    assert meta["mode"] == "development" and meta["status"] == "completed"
    saved = drive / "development" / meta["checkpoint"]
    assert digest(saved) == meta["checkpoint_sha256"]
    assert tf.keras.models.load_model(saved, compile=False).count_params() == 7283
    assert read_json(drive / path.relative_to(active)) == meta
    with pytest.raises(ValueError, match="provenance"):
        load_parent(path, "official", {"sha256": "different"})


@pytest.mark.parametrize("fault", [None, "size", "bounds", "duplicate", "overlap", "hash", "unapproved"])
def test_split_manifest(tmp_path, fault):
    train, val = np.arange(50000), np.arange(50000, 60000)
    if fault == "size":
        train = train[:-1]
    elif fault == "bounds":
        val[-1] = 60000
    elif fault == "duplicate":
        train[1] = train[0]
    elif fault == "overlap":
        train[0] = val[0]
    manifest = {"approved": fault != "unapproved", "dataset": "Fashion-MNIST",
                "seed": 42, "pipeline_version": "fixture"}
    for key, idx in (("train", train), ("validation", val)):
        path = tmp_path / f"{key}.npy"
        np.save(path, idx)
        manifest[key] = {"file": path.name, "sha256": digest(path)}
    if fault == "hash":
        manifest["validation"]["sha256"] = "bad"
    path = tmp_path / "manifest.json"
    write_json(path, manifest)
    if fault:
        with pytest.raises(ValueError):
            read_split(path)
    else:
        _, indices = read_split(path)
        train_y, test_y = np.arange(60000) % 10, np.arange(10000) % 10
        validate_distribution(indices, train_y, test_y)
        train_y[0] = 1
        with pytest.raises(ValueError, match="distribution"):
            validate_distribution(indices, train_y, test_y)


@pytest.mark.parametrize("fault", ["scale", "shape", "labels", "finite", "channels", "batch"])
def test_invalid_batch_rejected(fault):
    images = np.zeros((2, 96, 96, 3), np.float32)
    labels = np.zeros(2, np.int32)
    if fault == "scale":
        images.fill(256)
    elif fault == "shape":
        images = images[:, :90]
    elif fault == "labels":
        labels[0] = 10
    elif fault == "finite":
        images.fill(np.nan)
    elif fault == "channels":
        images[..., 1] = 8
    ds = tf.data.Dataset.from_tensor_slices((images, labels)).batch(2)
    with pytest.raises((tf.errors.InvalidArgumentError, ValueError)):
        next(iter(checked_dataset(ds, "efficientnet_b0", 2, 1 if fault == "batch" else 2)))


def test_loader_handoff_uses_approved_indices_and_preserves_validation_order(tmp_path, monkeypatch):
    from src import member2_data

    indices = {"train": np.arange(50000), "validation": np.arange(50000, 60000)}
    record = {"pipeline_version": "fixture", "train": {"sha256": "t"}, "validation": {"sha256": "v"}}
    manifest = tmp_path / "fixture.json"
    write_json(manifest, record)
    monkeypatch.setattr(member2_data, "read_split", lambda path: (record, indices))
    y = np.arange(60000, dtype=np.int32) % 10
    test_y = y[:10000]
    monkeypatch.setattr(member2_data.data_loader, "load_fashion_mnist",
                        lambda: ((None, y), (None, test_y)))

    def loader(*, model_name, batch_size, seed, train_indices, validation_indices):
        assert seed == 42 and model_name == "separable_cnn"
        np.testing.assert_array_equal(train_indices, indices["train"])
        np.testing.assert_array_equal(validation_indices, indices["validation"])

        def batches(labels):
            ds = tf.data.Dataset.from_tensor_slices(labels)
            return ds.map(lambda label: (tf.zeros((28, 28, 1)), label)).batch(batch_size)

        # A misordered test split must fail only when a test consumer iterates it.
        return batches(y[train_indices]), batches(y[validation_indices]), batches(test_y[::-1].copy())

    monkeypatch.setattr(member2_data.data_loader, "get_datasets", loader, raising=False)
    train, val, test = member2_data.get_datasets("separable_cnn", 64, 42, manifest)
    assert next(iter(train))[0].shape == (64, 28, 28, 1)
    np.testing.assert_array_equal(next(iter(val))[1].numpy(), y[50000:50064])
    with pytest.raises(tf.errors.InvalidArgumentError, match="approved order"):
        next(iter(test))
