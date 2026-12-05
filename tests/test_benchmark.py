import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from src import benchmark
from src.separable_cnn import build_separable_cnn
from src.utils import digest, read_json, write_json


def test_warmups_and_sync_excluded_from_samples():
    calls = []

    class Output:
        def numpy(self):
            calls.append("sync")

    ticks = iter([0, 1_000_000, 2_000_000, 5_000_000])
    stats = benchmark.measure_latency(Output, 20, 2, clock=lambda: next(ticks))
    assert calls == ["sync"] * 22
    assert stats["mean_ms"] == 2 and stats["median_ms"] == 2
    assert stats["std_ms"] == 1 and stats["p95_ms"] == pytest.approx(2.9)


def test_registry_benchmark(tmp_path):
    model = build_separable_cnn()
    path = tmp_path / "fixture.keras"
    model.save(path)
    meta_path = tmp_path / "runs/E02/fixture/metadata.json"
    meta_path.parent.mkdir(parents=True)
    meta = {"experiment_id": "E02", "run_id": "fixture", "model": model.name, "precision": "float32",
            "status": "completed", "mode": "official", "split": {"sha256": "a" * 64},
            "input_shape": [28, 28, 1], "trainable_params": 7283, "total_params": 7283,
            "checkpoint": path.name, "checkpoint_sha256": digest(path), "training_seconds": 1.0}
    write_json(meta_path, meta)
    registry = tmp_path / "registry.json"
    write_json(registry, {"E02": str(meta_path), "E03": "missing.json"})
    out = tmp_path / "out"
    frame, missing = benchmark.benchmark_registry(registry, out)
    assert set(missing) == set(benchmark.IDS) - {"E02"}
    assert list(pd.read_csv(out / "benchmark_results.csv")) == list(benchmark.COLUMNS)
    row = frame.iloc[0]
    assert row.total_params == row.trainable_params == 7283 and row.non_trainable_params == 0
    assert row.size_bytes == path.stat().st_size and row.size_mb == row.size_bytes / 1e6
    for key in ("mean_ms", "median_ms", "std_ms", "p95_ms"):
        assert np.isfinite(row[key]) and row[key] >= 0
    assert len(list(out.glob("*.png"))) == 3
    assert read_json(out / "benchmark_metadata.json")["missing"] == missing
    meta["mode"] = "development"
    write_json(meta_path, meta)
    with pytest.raises(ValueError, match="Ineligible"):
        benchmark.benchmark_registry(registry, tmp_path / "rejected")
