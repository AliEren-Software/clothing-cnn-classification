
import tensorflow as tf

BACKBONE = "mobilenetv2"


def build_mobilenet_v2(input_shape=(96, 96, 3), num_classes=10,
                       dropout=0.3, weights="imagenet"):
    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
    )

    base = tf.keras.Model(base.inputs, base.outputs[0], name=BACKBONE)
    base.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="classes"
    )(x)

    return tf.keras.Model(
        inputs, outputs, name="mobilenet_v2_classifier"
    )


def configure_frozen_backbone(model):
    model.get_layer(BACKBONE).trainable = False


def configure_fine_tuning(model):
    base = model.get_layer(BACKBONE)

    for name in ("block_16_depthwise", "block_16_project", "Conv_1"):
        base.get_layer(name)

    base.trainable = True

    for layer in base.layers:
        selected = (
            layer.name.startswith("block_16_")
            or layer.name in ("Conv_1", "Conv_1_bn")
        )

        layer.trainable = (
            selected
            and not isinstance(layer, tf.keras.layers.BatchNormalization)
        )
