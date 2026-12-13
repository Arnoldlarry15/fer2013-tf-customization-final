"""FER-2013 baseline and custom CNN architectures."""

import tensorflow as tf

from src.models import HardSwish, ResidualConv, SqueezeExcite2D, Swish


def _get_activation(name, learnable_beta=False):
    """Return a fresh activation layer for the requested activation."""
    name = name.lower()

    if name == "relu":
        return tf.keras.layers.ReLU()

    if name == "swish":
        return Swish(learnable_beta=learnable_beta)

    if name == "hard_swish":
        return HardSwish()

    raise ValueError(
        "Unsupported activation. Choose 'relu', 'swish', or 'hard_swish'."
    )


def build_baseline_cnn(
    input_shape=(48, 48, 1),
    num_classes=7,
    dropout_rate=0.25,
    name="fer2013_baseline_cnn",
):
    """Build a conventional CNN baseline using ReLU activations."""
    inputs = tf.keras.Input(shape=input_shape, name="image")

    x = inputs

    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)

        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)

        x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
        x = tf.keras.layers.Dropout(dropout_rate)(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        name="logits",
    )(x)

    return tf.keras.Model(inputs, outputs, name=name)


def build_custom_cnn(
    input_shape=(48, 48, 1),
    num_classes=7,
    activation="swish",
    learnable_beta=False,
    dropout_rate=0.25,
    residual_dropout=0.10,
    use_residual=True,
    use_se=True,
    se_reduction=16,
    name="fer2013_custom_cnn",
):
    """Build a CNN using configurable custom components."""
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must be in the range [0, 1).")

    if not 0.0 <= residual_dropout < 1.0:
        raise ValueError("residual_dropout must be in the range [0, 1).")

    if num_classes <= 1:
        raise ValueError("num_classes must be greater than one.")

    inputs = tf.keras.Input(shape=input_shape, name="image")

    x = inputs

    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = _get_activation(activation, learnable_beta)(x)

        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = _get_activation(activation, learnable_beta)(x)

        if use_residual:
            x = ResidualConv(
                dropout_rate=residual_dropout,
                activation=activation,
            )(x)

        if use_se:
            x = SqueezeExcite2D(
                r=se_reduction,
                activation=activation,
            )(x)

        x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
        x = tf.keras.layers.Dropout(dropout_rate)(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, use_bias=True)(x)
    x = _get_activation(activation, learnable_beta)(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        name="logits",
    )(x)

    return tf.keras.Model(inputs, outputs, name=name)
