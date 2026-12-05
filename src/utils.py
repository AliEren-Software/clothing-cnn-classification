"""Small shared helpers for portable, reproducible experiment artifacts."""
import hashlib
import json
import os
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_id():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:12]}"


def environment():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"],
                                             cwd=ROOT, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    gpu = [tf.config.experimental.get_device_details(d).get("device_name", d.name)
           for d in tf.config.list_physical_devices("GPU")]
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    return {"git_commit": commit, "git_dirty": dirty, "python": platform.python_version(),
            "tensorflow": tf.__version__, "keras": tf.keras.__version__, "gpu": gpu,
            "cpu": cpu, "cpu_count": os.cpu_count(), "platform": platform.platform(),
            "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()
                         if d.metadata["Name"]}}


def parameter_counts(model):
    import math
    total = model.count_params()
    trainable = sum(math.prod(w.shape) for w in model.trainable_weights)
    return {"total_params": total, "trainable_params": trainable,
            "non_trainable_params": total - trainable}


def configure_precision():
    if tf.keras.backend.backend() != "tensorflow":
        raise RuntimeError("Set KERAS_BACKEND=tensorflow before importing Keras")
    tf.keras.mixed_precision.set_global_policy("float32")
    tf.config.experimental.enable_tensor_float_32_execution(False)
