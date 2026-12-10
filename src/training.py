"""Experiment configuration, shared compilation and offline/official run lifecycle."""
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from .standard_cnn import build_standard_cnn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from .callbacks import BestValidation, MacroF1
from .efficientnet_b0 import build_efficientnet_b0, configure_fine_tuning
from .shared_data import CLASS_NAMES, DEFAULT_MANIFEST, SHAPES, official_datasets, synthetic_datasets
from .separable_cnn import build_separable_cnn
from .utils import ROOT, configure_precision, digest, environment, parameter_counts, read_json, run_id, write_json

from .mobilenet_v2 import build_mobilenet_v2
from .mobilenet_v2 import configure_fine_tuning as configure_mobilenet_fine_tuning
from .resnet50 import build_resnet50
from .resnet50 import configure_fine_tuning as configure_resnet_fine_tuning

EXPERIMENTS = ("E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "A03", "A04")

def load_config(experiment, **overrides):
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {experiment}")
    shared = read_json(ROOT / "configs/training.json")
    spec = read_json(ROOT / f"configs/experiments/{experiment}.json")
    config = dict(shared["training"], **spec, seed=shared["dataset"]["random_seed"],
                  precision="float32", augmentation=shared["augmentation"], zero_division=0,
                  num_classes=shared["dataset"]["num_classes"])
    scratch = spec["model"] in ("standard_cnn", "separable_cnn")
    if scratch:
        architecture = shared["scratch_models"]
        config["filters"] = (shared["ablation"]["depth_filters"] if spec.get("ablation") == "depth"
                             else architecture["filters"])
        config["dense_units"] = architecture["dense_units"]
        fixed = {"kernel_size": 3, "padding": "same", "activation": "relu", "pool_size": 2,
                 "output_activation": "softmax"}
        if any(architecture[k] != v for k, v in fixed.items()):
            raise ValueError("Shared scratch architecture changed. Coordinate E01/E02 before training.")
        config.update(fixed)
    else:
        architecture = shared["pretrained_models"]
        if architecture["weights"] != "imagenet" or architecture["include_top"]:
            raise ValueError("Official pretrained models require ImageNet weights and include_top=False")
    config.update(input_shape=architecture["input_shape"], dropout=architecture["dropout"],
                  weights=None if scratch else architecture["weights"])
    if spec.get("ablation") == "dropout":
        config["dropout"] = shared["ablation"]["dropout_values"][0]
    if spec["method"] == "fine_tuning":
        config.update(shared["fine_tuning"])
        if config["freeze_batch_normalization"] is not True:
            raise ValueError("Fine-tuning requires frozen BatchNormalization")
    if (tuple(config["input_shape"]) != SHAPES[config["model"]]
            or config["num_classes"] != len(CLASS_NAMES) or config["seed"] != 42):
        raise ValueError("Shared training settings conflict with the Fashion-MNIST data contract")
    for key, value in overrides.items():
        if key not in {"epochs", "learning_rate", "batch_size"}:
            raise ValueError(f"Unsupported override {key}")
        if value is not None:
            config[key] = value
    for key in ("epochs", "batch_size", "early_stopping_patience"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if (config["optimizer"], config["loss"], config["selection_metric"]) != (
            "adam", "sparse_categorical_crossentropy", "val_macro_f1"):
        raise ValueError("Unsupported optimizer, loss or selection metric")
    return config


def compile_model(model, learning_rate):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"), MacroF1()])


def layer_inventory(model):
    result = {"trainable": [], "frozen": []}

    def visit(container, prefix=""):
        for layer in container.layers:
            name = prefix + layer.name
            if isinstance(layer, tf.keras.Model):
                visit(layer, name + "/")
            else:
                result["trainable" if layer.trainable else "frozen"].append(name)

    visit(model)
    return result


def fit_model(model, train_ds, val_ds, config, directory, selection):
    compile_model(model, config["learning_rate"])
    callbacks = [tf.keras.callbacks.CSVLogger(str(directory / "history.csv")),
                 selection, tf.keras.callbacks.TensorBoard(log_dir=str(directory / "tensorboard"))]
    return model.fit(train_ds, validation_data=val_ds, epochs=config["epochs"],
                     callbacks=callbacks, shuffle=False, verbose=2).history


def plot_history(history, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, metric in zip(axes, ("loss", "accuracy", "macro_f1")):
        for prefix, label in (("", "Training"), ("val_", "Validation")):
            values = history[prefix + metric]
            ax.plot(range(1, len(values) + 1), values, label=label, marker=".")
        ax.set(xlabel="Epoch", ylabel=metric.replace("_", " ").title())
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)



def load_parent(metadata_path, mode, split, experiment="E06"):
    parent_experiment = {
        "E04": "E03",
        "E06": "E05",
        "E08": "E07"
    }[experiment]

    if not metadata_path:
        raise ValueError(
            f"{experiment} requires --parent-metadata from {parent_experiment}"
        )

    path = Path(metadata_path).resolve()
    record = read_json(path)

    if (
        record["experiment_id"] != parent_experiment
        or record["status"] != "completed"
        or record["mode"] != mode
        or record["split"]["sha256"] != split["sha256"]
        or (mode == "official" and record["weight_source"] != "imagenet")
    ):
        raise ValueError("Parent checkpoint provenance or split mismatch")

    checkpoint = path.parents[3] / record["checkpoint"]

    if digest(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("Parent checkpoint checksum mismatch")

    return tf.keras.models.load_model(checkpoint, compile=False), record["run_id"]



def copy_checkpoint(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial.keras")
    shutil.copyfile(source, tmp)
    if digest(source) != digest(tmp):
        raise IOError(f"Checkpoint copy checksum mismatch: {target}")
    tf.keras.models.load_model(tmp, compile=False)
    tmp.replace(target)


def run_experiment(experiment, *, output=ROOT, manifest=DEFAULT_MANIFEST, development=False,
                   parent_metadata=None, persist=None, allow_cpu=False, **overrides):
    config = load_config(experiment, **overrides)
    mode = "development" if development else "official"
    if development:
        config.update(weights=None, epochs=1)
    root = Path(output).resolve()
    drive = Path(persist).resolve() if persist else None
    if root == drive:
        raise ValueError("Choose separate active and persistence directories")
    if development:
        root = root / "development"
        if drive:
            drive = drive / "development"
    identifier = run_id()
    relative_run = Path("runs") / experiment / identifier
    relative_checkpoint = Path("checkpoints") / experiment / f"{identifier}.keras"
    directory = root / relative_run
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint = root / relative_checkpoint
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    config.update(mode=mode, manifest=str(manifest) if not development else None,
                  parent_metadata=str(parent_metadata) if parent_metadata else None,
                  allow_cpu=allow_cpu, persist=str(drive) if drive else None)
    write_json(directory / "config.json", config)
    meta = dict(experiment_id=experiment, run_id=identifier, author=("Ömer Burak Çakar" if experiment in ("E01", "E03", "E04")
                       else "Eda Özbey" if experiment in ("E07", "E08") else "Ali Eren Uysal"), status="incomplete",
                mode=mode, started_utc=datetime.now(timezone.utc).isoformat(),
                checkpoint=relative_checkpoint.as_posix(), input_shape=config["input_shape"],
                model=config["model"], class_names=CLASS_NAMES, precision=config["precision"], seed=config["seed"],
                weight_source=config["weights"], batch_size=config["batch_size"],
                optimizer=config["optimizer"], learning_rate=config["learning_rate"],
                max_epochs=config["epochs"], augmentation=config["augmentation"],
                
                preprocessing=(
                    "float32 [-1,1] grayscale RGB, MobileNetV2 preprocessing"
                    if config["model"] == "mobilenet_v2"
                    else "float32 [0,1] grayscale"
                    if config["model"] in ("standard_cnn", "separable_cnn")
                    else "float32 [0,255] grayscale RGB, internal ResNet50 caffe mean subtraction"
                    if config["model"] == "resnet50"
                    else "float32 [0,255] grayscale RGB, internal rescaling"
                ))


    meta_path = directory / "metadata.json"
    write_json(meta_path, meta)

    def snapshot():
        if drive:
            copy_checkpoint(checkpoint, drive / relative_checkpoint)
            dest = drive / relative_run
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "metadata.json", "history.csv"):
                shutil.copy2(directory / name, dest / name)

    try:
        meta["environment"] = environment()
        tf.keras.utils.set_random_seed(config["seed"])
        configure_precision()
        meta["tensor_float_32_execution"] = tf.config.experimental.tensor_float_32_execution_enabled()
        try:
            tf.config.experimental.enable_op_determinism()
            meta["determinism"] = "TensorFlow op determinism enabled"
        except (AttributeError, RuntimeError) as exc:
            meta["determinism"] = str(exc)
        if development:
            train, val = synthetic_datasets(config["model"], config["batch_size"], config["seed"])
            split = {"sha256": "synthetic-v1", "manifest": None}
            meta["augmentation"] = None
        else:
            if not Path(manifest).is_file():
                raise FileNotFoundError(f"Official training requires the approved manifest: {manifest}")
            if not meta["environment"]["gpu"] and not allow_cpu:
                raise RuntimeError("Official CPU training requires --allow-cpu")
            (train, val, _), split = official_datasets(config["model"], config["batch_size"],
                                                       config["seed"], manifest)
        meta["split"] = split
        
        if config["method"] == "fine_tuning":
            model, parent_id = load_parent(
                parent_metadata, mode, split, experiment
            )
            meta["parent_run_id"] = parent_id
            if experiment == "E06":
                meta["parent_e05_run_id"] = parent_id

            if experiment == "E04":
                configure_mobilenet_fine_tuning(model)
            elif experiment == "E08":
                configure_resnet_fine_tuning(model)
            else:
                configure_fine_tuning(model)

        elif config["model"] == "mobilenet_v2":
            model = build_mobilenet_v2(
                config["input_shape"],
                config["num_classes"],
                config["dropout"],
                config["weights"]
            )

        elif config["model"] == "resnet50":
            model = build_resnet50(
                config["input_shape"],
                config["num_classes"],
                config["dropout"],
                config["weights"]
            )

        elif config["model"] == "efficientnet_b0":
            model = build_efficientnet_b0(
                config["input_shape"],
                config["num_classes"],
                config["dropout"],
                config["weights"]
            )

        elif config["model"] == "standard_cnn":
            model = build_standard_cnn(
                config["input_shape"],
                config["num_classes"],
                config["filters"],
                config["dense_units"],
                config["dropout"]
            )

        else:
            model = build_separable_cnn(
                config["input_shape"],
                config["num_classes"],
                config["filters"],
                config["dense_units"],
                config["dropout"]
            )


        meta.update(parameter_counts(model))
        meta["feature_map_shape"] = list(model.get_layer("global_pool").input.shape[1:])
        write_json(directory / "trainable_layers.json", layer_inventory(model))
        with (directory / "model_summary.txt").open("w", encoding="utf-8") as stream:
            model.summary(print_fn=lambda line: print(line, file=stream))
        write_json(meta_path, meta)
        selector = BestValidation(checkpoint, config["early_stopping_patience"], snapshot)
        start = time.perf_counter()
        history = fit_model(model, train, val, config, directory, selector)
        meta.update(training_seconds=time.perf_counter() - start, actual_epochs=len(history["loss"]),
                    best_epoch=selector.best_epoch, best_val_macro_f1=selector.best_f1,
                    best_val_loss=selector.best_loss, best_val_accuracy=selector.best_logs["val_accuracy"],
                    checkpoint_sha256=digest(checkpoint))
        write_json(directory / "history.json", history)
        plot_history(history, directory / "training_curves.png")
        summary_keys = ("experiment_id", "run_id", "mode", "actual_epochs", "training_seconds",
                        "best_epoch", "best_val_macro_f1", "best_val_loss", "best_val_accuracy",
                        "total_params", "trainable_params", "feature_map_shape", "checkpoint")
        write_json(directory / "summary.json", {k: meta[k] for k in summary_keys})
        if drive:
            shutil.copytree(directory, drive / relative_run, dirs_exist_ok=True)
        meta.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(meta_path, meta)
        if drive:
            write_json(drive / relative_run / "metadata.json", meta)
    except BaseException as exc:
        meta.update(status="incomplete", failure_reason=f"{type(exc).__name__}: {exc}")
        write_json(meta_path, meta)
        if drive:
            shutil.copytree(directory, drive / relative_run, dirs_exist_ok=True)
        raise
    return meta_path
