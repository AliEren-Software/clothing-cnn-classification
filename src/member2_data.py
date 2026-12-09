"""Adapter for Member 1's approved loader. This module never creates a split."""
from pathlib import Path
import hashlib

import numpy as np
import tensorflow as tf

from . import data_loader, preprocessing
from .utils import ROOT, digest, read_json

DEFAULT_MANIFEST = ROOT / "splits/split_manifest.json"
MEMBER1_MANIFEST_SHA = "468809d7f09239a6814480c3a6691ced0dc8bdfe14552b4e0917464cb9490c53"
CLASS_NAMES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt",
               "Sneaker", "Bag", "Ankle boot")


SHAPES = {
    "standard_cnn": (28, 28, 1),
    "separable_cnn": (28, 28, 1),
    "mobilenet_v2": (96, 96, 3),
    "efficientnet_b0": (96, 96, 3),
    "resnet50": (96, 96, 3)
}



def read_split(manifest):
    path = Path(manifest)
    if not path.is_file():
        raise FileNotFoundError(f"Official training requires Member 1's approved manifest: {path}")
    record = read_json(path)
    if "train_indices_file" in record:
        # Pin the reviewed publication, accounting for Git's Windows line endings.
        published_hash = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if published_hash != MEMBER1_MANIFEST_SHA:
            raise ValueError("Unrecognized Member 1 split publication")
        record.update(approved=True, pipeline_version="49c493e",
                      train={"file": record["train_indices_file"],
                             "sha256": "767f3f703546ff1e6fdbf1316efc17a7f68e42136f276c8e2d85cce19924b793"},
                      validation={"file": record["validation_indices_file"],
                                  "sha256": "50b6cf5e9ba9fb12df52c2a295a58b916fc35f121335abc2189c785906a1f88e"})
    if (record.get("dataset") != "Fashion-MNIST" or record.get("approved") is not True
            or record.get("seed") != 42 or not record.get("pipeline_version")):
        raise ValueError("Expected approved Fashion-MNIST manifest, seed 42 and pipeline_version")
    if tuple(record.get("class_names", CLASS_NAMES)) != CLASS_NAMES:
        raise ValueError("Unexpected Fashion-MNIST class order")
    indices = {}
    for key, size in (("train", 50000), ("validation", 10000)):
        item = record[key]
        index_file = path.parent / item["file"]
        if digest(index_file) != item["sha256"]:
            raise ValueError(f"{key} split checksum mismatch")
        idx = np.load(index_file, allow_pickle=False)
        if (idx.shape != (size,) or not np.issubdtype(idx.dtype, np.integer)
                or idx.min() < 0 or idx.max() >= 60000 or len(np.unique(idx)) != size):
            raise ValueError(f"Invalid {key} split size, bounds, dtype or duplicate indices")
        indices[key] = idx
    if np.intersect1d(indices["train"], indices["validation"]).size:
        raise ValueError("Train and validation indices overlap")
    return record, indices


def validate_distribution(indices, train_labels, test_labels):
    if train_labels.shape != (60000,) or test_labels.shape != (10000,):
        raise ValueError("Expected official Fashion-MNIST label arrays")
    for labels, per_class in ((train_labels[indices["train"]], 5000),
                              (train_labels[indices["validation"]], 1000), (test_labels, 1000)):
        if not np.array_equal(np.bincount(labels, minlength=10), np.full(10, per_class)):
            raise ValueError("Fashion-MNIST split class distribution mismatch")


def checked_dataset(ds, model_name, batch_size, sample_count, ordered_labels=None):
    image_shape = SHAPES[model_name]
    x_spec, y_spec = ds.element_spec
    if x_spec.dtype != tf.float32 or not y_spec.dtype.is_integer:
        raise ValueError("Expected float32 images and integer labels")
    batches = (sample_count + batch_size - 1) // batch_size
    ds = ds.apply(tf.data.experimental.assert_cardinality(batches))
    if ordered_labels is not None:
        ordered_labels = tf.convert_to_tensor(ordered_labels, dtype=y_spec.dtype)

    def check(index, batch):
        x, y = batch
        x = tf.ensure_shape(x, (None, *image_shape))
        y = tf.ensure_shape(y, (None,))
        expected = tf.minimum(tf.cast(batch_size, tf.int64), sample_count - index * batch_size)
        tf.debugging.assert_equal(tf.shape(y)[0], tf.shape(x)[0])
        tf.debugging.assert_equal(tf.shape(x, out_type=tf.int64)[0], expected)
        if ordered_labels is not None:
            start = index * batch_size
            tf.debugging.assert_equal(y, ordered_labels[start:start + expected],
                                      message="Dataset labels differ from the approved order")
        tf.debugging.assert_all_finite(x, "Non-finite pixels")
        
        if model_name == "mobilenet_v2":
            minimum, maximum = -1.0, 1.0
        elif model_name in ("efficientnet_b0", "resnet50"):
            minimum, maximum = 0.0, 255.0
        else:
            minimum, maximum = 0.0, 1.0

        tf.debugging.assert_greater_equal(tf.reduce_min(x), minimum)
        tf.debugging.assert_less_equal(tf.reduce_max(x), maximum)

        if image_shape[-1] == 3:
            tf.debugging.assert_equal(x[..., 0], x[..., 1])
            tf.debugging.assert_equal(x[..., 0], x[..., 2])
        tf.debugging.assert_greater_equal(y, tf.cast(0, y.dtype))
        tf.debugging.assert_less(y, tf.cast(10, y.dtype))
        return x, y

    return ds.enumerate().map(check).prefetch(tf.data.AUTOTUNE)


def member1_batches(images, labels, model_name, batch_size, seed, training=False):
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        ds = ds.shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)
    augmentation = preprocessing.build_training_augmentation() if training else None

    def transform(raw, y):
        x = tf.numpy_function(lambda batch: preprocessing.preprocess_images(batch, model_name),
                              [raw], tf.float32)
        x = tf.ensure_shape(x, (None, *SHAPES[model_name]))
        if augmentation is not None:
            x = augmentation(x, training=True)
        return x, y

    return ds.batch(batch_size).map(transform)


def official_datasets(model_name, batch_size, seed, manifest):
    record, indices = read_split(manifest)
    loader = getattr(data_loader, "get_datasets", None)
    (images, y), (test_images, test_y) = data_loader.load_fashion_mnist()
    validate_distribution(indices, y, test_y)
    if loader is None:
        t, v = indices["train"], indices["validation"]
        train = member1_batches(images[t], y[t], model_name, batch_size, seed, training=True)
        val = member1_batches(images[v], y[v], model_name, batch_size, seed)
        test = member1_batches(test_images, test_y, model_name, batch_size, seed)
    else:
        train, val, test = loader(model_name=model_name, batch_size=batch_size, seed=seed,
                                  train_indices=indices["train"], validation_indices=indices["validation"])
    checked = (checked_dataset(train, model_name, batch_size, 50000),
               checked_dataset(val, model_name, batch_size, 10000, y[indices["validation"]]),
               checked_dataset(test, model_name, batch_size, 10000, test_y))
    if model_name in ("efficientnet_b0", "resnet50"):
        # The first official validation batch contains visible garments.
        tf.debugging.assert_greater(tf.reduce_max(next(iter(checked[1]))[0]), 1.,
                                    message=f"{model_name} pixels appear externally normalized")
    split_hash = MEMBER1_MANIFEST_SHA if "train_indices_file" in record else digest(manifest)
    return checked, {"manifest": str(manifest), "sha256": split_hash,
                     "pipeline_version": record["pipeline_version"],
                     "indices_sha256": {k: record[k]["sha256"] for k in indices}}


def get_datasets(model_name, batch_size=64, seed=42, manifest=DEFAULT_MANIFEST):
    datasets, _ = official_datasets(model_name, batch_size, seed, manifest)
    return datasets



def synthetic_datasets(model_name, batch_size, seed):
    def create(salt):
        n = 8
        height, width, channels = SHAPES[model_name]
        x = tf.random.stateless_uniform((n, height, width, 1), [seed, salt])

        if channels == 3:
            x = tf.image.grayscale_to_rgb(x)

            if model_name == "mobilenet_v2":
                x = x * 2.0 - 1.0
            else:
                x = x * 255.0

        pairs = tf.data.Dataset.from_tensor_slices(
            (x, tf.range(n) % 10)
        ).batch(batch_size)

        return checked_dataset(pairs, model_name, batch_size, n)

    return create(1), create(2)

