"""Epoch-wide sparse Macro-F1 and lexicographic checkpoint selection."""
import math
from pathlib import Path

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="ClothingCNN")
class MacroF1(tf.keras.metrics.Metric):
    def __init__(self, num_classes=10, name="macro_f1", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.matrix = self.add_weight(name="confusion", shape=(num_classes, num_classes),
                                      initializer="zeros", dtype=self.dtype)

    def update_state(self, y_true, y_pred, sample_weight=None):
        labels = tf.reshape(y_true, [-1])
        weights = None
        if sample_weight is not None:
            weights = tf.broadcast_to(tf.reshape(sample_weight, [-1]), tf.shape(labels))
        counts = tf.math.confusion_matrix(
            labels, tf.argmax(y_pred, axis=-1), num_classes=self.num_classes,
            weights=weights, dtype=self.dtype,
        )
        self.matrix.assign_add(counts)

    def result(self):
        denominator = tf.reduce_sum(self.matrix, axis=0) + tf.reduce_sum(self.matrix, axis=1)
        return tf.reduce_mean(tf.math.divide_no_nan(2 * tf.linalg.diag_part(self.matrix), denominator))

    def reset_state(self):
        self.matrix.assign(tf.zeros_like(self.matrix))

    def get_config(self):
        return {**super().get_config(), "num_classes": self.num_classes}


class BestValidation(tf.keras.callbacks.Callback):
    """A loss tie-break may replace the checkpoint but never resets F1 patience."""

    def __init__(self, path, patience, on_saved=None):
        super().__init__()
        self.path = Path(path)
        self.patience = patience
        self.on_saved = on_saved
        self.best_f1, self.best_loss = -math.inf, math.inf
        self.best_epoch, self.wait = 0, 0
        self.best_logs = {}

    def on_epoch_end(self, epoch, logs=None):
        score, loss = float(logs["val_macro_f1"]), float(logs["val_loss"])
        if not math.isfinite(score) or not math.isfinite(loss):
            raise ValueError("Non-finite validation metric or loss")
        improved = score > self.best_f1
        self.wait = 0 if improved else self.wait + 1
        if improved or (score == self.best_f1 and loss < self.best_loss):
            temporary = self.path.with_suffix(".partial.keras")
            self.model.save(temporary)
            temporary.replace(self.path)
            self.best_epoch, self.best_f1, self.best_loss = epoch + 1, score, loss
            self.best_logs = {k: float(v) for k, v in logs.items()}
            if self.on_saved:
                self.on_saved()
        if self.wait >= self.patience:
            self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_epoch:
            selected = tf.keras.models.load_model(self.path, compile=False)
            self.model.set_weights(selected.get_weights())
