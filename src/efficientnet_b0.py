"""EfficientNetB0 transfer learning with a serializable nested backbone."""
import tensorflow as tf

BACKBONE = "efficientnetb0"


def build_efficientnet_b0(input_shape=(96, 96, 3), num_classes=10,
                          dropout=0.3, weights="imagenet"):
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights=weights, input_shape=input_shape,
    )
    # A named functional wrapper also works with versions lacking a name argument.
    base = tf.keras.Model(base.inputs, base.outputs[0], name=BACKBONE)
    base.trainable = False
    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="classes")(x)
    return tf.keras.Model(inputs, outputs, name="efficientnet_b0_classifier")


def configure_frozen_backbone(model):
    model.get_layer(BACKBONE).trainable = False


def configure_fine_tuning(model):
    base = model.get_layer(BACKBONE)
    # Fail visibly if the installed application's naming scheme changes.
    for name in ("block7a_project_conv", "block7a_dwconv", "top_conv"):
        base.get_layer(name)
    base.trainable = True
    for layer in base.layers:
        selected = layer.name.startswith("block7a_") or layer.name == "top_conv"
        layer.trainable = selected and not isinstance(layer, tf.keras.layers.BatchNormalization)
