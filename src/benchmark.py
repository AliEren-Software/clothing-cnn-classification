"""One-session, synchronized model-only benchmark of approved native checkpoints."""
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf

from .utils import ROOT, configure_precision, digest, environment, parameter_counts, read_json, write_json

IDS = tuple(f"E{i:02d}" for i in range(1, 9))
COLUMNS = ("experiment_id", "run_id", "model", "input_shape", "device", "precision",
           "total_params", "trainable_params", "non_trainable_params", "size_bytes", "size_mb",
           "mean_ms", "median_ms", "std_ms", "p95_ms", "training_seconds", "checkpoint_sha256")


def measure_latency(infer, warmup, iterations, clock=time.perf_counter_ns):
    for _ in range(warmup):
        infer().numpy()
    measurements = []
    for _ in range(iterations):
        start = clock()
        infer().numpy()
        measurements.append((clock() - start) / 1e6)
    return {"mean_ms": float(np.mean(measurements)), "median_ms": float(np.median(measurements)),
            "std_ms": float(np.std(measurements)), "p95_ms": float(np.percentile(measurements, 95))}


def measure_checkpoint(path, metadata, device, device_name, policy):
    if digest(path) != metadata["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    with tf.device(device):
        model = tf.keras.models.load_model(path, compile=False)
        shape = tuple(metadata["input_shape"])
        if tuple(model.input_shape[1:]) != shape or model.output_shape[-1] != 10:
            raise ValueError("Checkpoint input/output shape mismatch")
        def check_precision(layer):
            if layer.compute_dtype != "float32":
                raise ValueError(f"Mixed precision at {layer.name}")
            if isinstance(layer, tf.keras.Model):
                for child in layer.layers:
                    check_precision(child)
        check_precision(model)
        counts = parameter_counts(model)
        total, trainable = metadata["total_params"], metadata["trainable_params"]
        if (total != counts["total_params"] or type(trainable) is not int
                or not 0 <= trainable <= total):
            raise ValueError("Parameter metadata inconsistent with checkpoint")
        # Zero is a valid deterministic black image at both project pixel scales.
        x = tf.zeros((1, *shape), dtype=tf.float32)

        @tf.function(autograph=False, jit_compile=False)
        def forward(images):
            return model(images, training=False)

        probe = forward(x)
        if device.rsplit("/", 1)[-1] not in probe.device:
            raise RuntimeError(f"TensorFlow placed output on unexpected device {probe.device}")
        times = measure_latency(lambda: forward(x), policy["warmup_iterations"],
                                policy["measurement_iterations"])
    size = path.stat().st_size
    return {**times, "experiment_id": metadata["experiment_id"], "run_id": metadata["run_id"],
            "model": metadata["model"], "device": device_name, "input_shape": "x".join(map(str, shape)),
            "precision": "float32", "total_params": total, "trainable_params": trainable,
            "non_trainable_params": total - trainable, "size_bytes": size, "size_mb": size / 1e6,
            "training_seconds": metadata["training_seconds"],
            "checkpoint_sha256": metadata["checkpoint_sha256"]}


def benchmark_registry(registry, output):
    registry, output = Path(registry).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(f"Select a new benchmark output directory: {output}")
    approved = read_json(registry)
    if not isinstance(approved, dict) or set(approved) - set(IDS):
        raise ValueError("Registry keys must be main experiment IDs E01–E08")
    policy = read_json(ROOT / "configs/training.json")["benchmark"]
    if (policy["batch_size"] != 1 or policy["warmup_iterations"] != 20
            or policy["measurement_iterations"] < 100):
        raise ValueError("Expected batch 1, 20 warm-ups and at least 100 measurements")
    configure_precision()
    env = environment()
    device = "/GPU:0" if env["gpu"] else "/CPU:0"
    name = env["gpu"][0] if env["gpu"] else env["cpu"]
    rows, missing = [], {}
    shared_split = None
    for experiment in IDS:
        item = approved.get(experiment)
        if not item:
            missing[experiment] = "No approved registry entry"
            continue
        meta_path = registry.parent / item
        if not meta_path.is_file():
            missing[experiment] = f"Missing metadata: {meta_path}"
            continue
        meta = read_json(meta_path)
        if (meta["status"] != "completed" or meta["mode"] != "official"
                or meta["experiment_id"] != experiment or meta["precision"] != "float32"
                or not math.isfinite(meta["training_seconds"]) or meta["training_seconds"] <= 0):
            raise ValueError(f"Ineligible run metadata for {experiment}")
        split = meta["split"]["sha256"]
        if len(split) != 64 or any(c not in "0123456789abcdef" for c in split):
            raise ValueError("Expected approved split manifest SHA-256")
        path = meta_path.parents[3] / meta["checkpoint"]
        if not path.is_file():
            missing[experiment] = f"Missing checkpoint: {path}"
            continue
        if shared_split is not None and split != shared_split:
            raise ValueError("Approved models use different split manifests")
        shared_split = split
        tf.keras.backend.clear_session()
        rows.append(measure_checkpoint(path, meta, device, name, policy))
    output.mkdir(parents=True, exist_ok=False)
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame.to_csv(output / "benchmark_results.csv", index=False)
    write_json(output / "benchmark_metadata.json", {
        "environment": env, "device": device, "device_name": name, "precision": "float32",
        "policy": policy, "tensor_float_32_execution": tf.config.experimental.tensor_float_32_execution_enabled(),
        "split_sha256": shared_split, "registry": str(registry),
        "entries": approved, "missing": missing, "rows": len(rows),
        "timing": "tf.function forward pass, training=False, includes .numpy() synchronization and host copy",
        "input": "Resident batch of one black image; excludes loading and external preprocessing",
    })
    if rows:
        for column, label, filename in (
            ("median_ms", "Median batch-1 latency (ms)", "latency_comparison.png"),
            ("total_params", "Total parameters", "parameter_comparison.png"),
            ("size_mb", "Native checkpoint size (MB)", "model_size_comparison.png"),
        ):
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.barplot(data=frame, x="experiment_id", y=column, color="steelblue", ax=ax)
            ax.set(xlabel="Experiment", ylabel=label)
            fig.tight_layout()
            fig.savefig(output / filename)
            plt.close(fig)
    return frame, missing
