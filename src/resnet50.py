"""ResNet50 transfer learning (E07 frozen, E08 fine-tuned) for Eda Özbey.

Inputs follow the EfficientNetB0 contract: 96 x 96 x 3 float32 pixels in [0, 255]
with three identical grayscale channels. The ResNet50 "caffe" preprocessing
(RGB->BGR and ImageNet mean subtraction) runs inside the model, so training
augmentation fills shifted borders with black and evaluation, benchmark and
demo pass the same raw [0, 255] batches. Because the three channels are
identical, the RGB->BGR swap does not change the input and only the per-channel
mean subtraction is needed. It is a standard Normalization layer, so the saved
.keras file loads without custom objects.
"""
import tensorflow as tf

BACKBONE = "resnet50"
# keras.applications.resnet50.preprocess_input means, in BGR order.
CAFFE_MEAN_BGR = (103.939, 116.779, 123.68)
FINE_TUNE_PREFIX = "conv5_block3_"


def build_resnet50(input_shape=(96, 96, 3), num_classes=10,
                   dropout=0.3, weights="imagenet"):
    base = tf.keras.applications.ResNet50(
        include_top=False, weights=weights, input_shape=input_shape,
    )
    base = tf.keras.Model(base.inputs, base.outputs[0], name=BACKBONE)
    base.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = tf.keras.layers.Normalization(
        mean=list(CAFFE_MEAN_BGR), variance=[1.0, 1.0, 1.0],
        name="resnet50_caffe_preprocessing",
    )(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="classes")(x)
    return tf.keras.Model(inputs, outputs, name="resnet50_classifier")


def configure_frozen_backbone(model):
    model.get_layer(BACKBONE).trainable = False


def configure_fine_tuning(model):
    """Unfreeze the last residual block (conv5_block3), keeping BatchNormalization frozen."""
    base = model.get_layer(BACKBONE)
    # Fail visibly if the installed application's naming scheme changes.
    for name in ("conv5_block3_1_conv", "conv5_block3_2_conv", "conv5_block3_3_conv"):
        base.get_layer(name)
    base.trainable = True
    for layer in base.layers:
        selected = layer.name.startswith(FINE_TUNE_PREFIX)
        layer.trainable = selected and not isinstance(layer, tf.keras.layers.BatchNormalization)
