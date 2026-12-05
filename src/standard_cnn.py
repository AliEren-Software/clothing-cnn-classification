
import tensorflow as tf


def build_standard_cnn(input_shape=(28, 28, 1), num_classes=10,
                       filters=(32, 64), dense_units=64, dropout=0.3):
    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = inputs

    for index, width in enumerate(filters, start=1):
        x = layers.Conv2D(
            width, 3, padding="same", activation="relu",
            use_bias=True, name=f"conv_{index}"
        )(x)
        x = layers.MaxPooling2D(
            2, strides=2, name=f"pool_{index}"
        )(x)

    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(dense_units, activation="relu", name="features")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classes")(x)

    return tf.keras.Model(inputs, outputs, name="standard_cnn")


if __name__ == "__main__":
    model = build_standard_cnn()
    model.summary()

    assert model.input_shape == (None, 28, 28, 1)
    assert model.output_shape == (None, 10)

    print("\nTotal parameters:", model.count_params())
    print("Standard CNN architecture test passed.")
