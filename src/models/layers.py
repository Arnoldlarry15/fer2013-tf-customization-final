"""Custom convolutional and attention layers for the FER-2013 project."""

import math

import tensorflow as tf

from src.models.activations import HardSwish


def _resolve_activation(activation):
    """Resolve built-in activations and custom activation layers."""
    if isinstance(activation, str) and activation.lower() == "hard_swish":
        return HardSwish()

    return tf.keras.activations.get(activation)


def _serialize_activation(activation):
    """Serialize built-in activations and custom activation layers."""
    if isinstance(activation, HardSwish):
        return "hard_swish"

    return tf.keras.activations.serialize(activation)


@tf.keras.utils.register_keras_serializable(package="FER2013")
class ResidualConv(tf.keras.layers.Layer):
    """Channel-preserving residual convolution block.

    Computes:

        y = x + alpha * Dropout(BN(Act(Conv(x))))

    where alpha = exp(log_alpha) is learnable.
    """

    def __init__(
        self,
        channels=None,
        kernel_size=3,
        dropout_rate=0.0,
        activation="swish",
        alpha_init=1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if channels is not None and channels <= 0:
            raise ValueError("channels must be positive.")

        if kernel_size <= 0:
            raise ValueError("kernel_size must be positive.")

        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in the range [0, 1).")

        if alpha_init <= 0:
            raise ValueError("alpha_init must be greater than zero.")

        self.channels = channels
        self.kernel_size = int(kernel_size)
        self.dropout_rate = float(dropout_rate)
        self.activation = _resolve_activation(activation)
        self.activation_config = _serialize_activation(self.activation)
        self.alpha_init = float(alpha_init)

        self.conv = None
        self.activation_layer = None
        self.batch_norm = None
        self.dropout = None
        self.log_alpha = None

    def build(self, input_shape):
        input_channels = input_shape[-1]

        if input_channels is None:
            raise ValueError("The input channel dimension must be known.")

        input_channels = int(input_channels)

        if self.channels is not None and self.channels != input_channels:
            raise ValueError(
                "ResidualConv must preserve channels: "
                f"received {input_channels} input channels and "
                f"{self.channels} requested output channels."
            )

        self.channels = input_channels

        self.conv = tf.keras.layers.Conv2D(
            filters=self.channels,
            kernel_size=self.kernel_size,
            strides=1,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
            name="conv",
        )

        if isinstance(self.activation, tf.keras.layers.Layer):
            self.activation_layer = self.activation
        else:
            self.activation_layer = tf.keras.layers.Activation(
                self.activation,
                name="activation",
            )

        self.batch_norm = tf.keras.layers.BatchNormalization(
            name="batch_norm",
        )

        self.dropout = tf.keras.layers.Dropout(
            self.dropout_rate,
            name="dropout",
        )

        self.log_alpha = self.add_weight(
            name="log_alpha",
            shape=(),
            initializer=tf.keras.initializers.Constant(math.log(self.alpha_init)),
            trainable=True,
        )

        super().build(input_shape)

    def call(self, inputs, training=None):
        outputs = self.conv(inputs)
        outputs = self.activation_layer(outputs)
        outputs = self.batch_norm(outputs, training=training)
        outputs = self.dropout(outputs, training=training)

        alpha = tf.cast(tf.exp(self.log_alpha), outputs.dtype)
        residual = tf.cast(inputs, outputs.dtype)

        return residual + alpha * outputs

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "channels": self.channels,
                "kernel_size": self.kernel_size,
                "dropout_rate": self.dropout_rate,
                "activation": self.activation_config,
                "alpha_init": self.alpha_init,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="FER2013")
class SqueezeExcite2D(tf.keras.layers.Layer):
    """Squeeze-and-Excitation attention for channels-last 2D features.

    The layer performs:

        GlobalAveragePooling2D
        -> Dense(channels // reduction)
        -> Activation
        -> Dense(channels)
        -> Sigmoid
        -> Channel-wise multiplication
    """

    def __init__(
        self,
        channels=None,
        r=16,
        activation="swish",
        **kwargs,
    ):
        super().__init__(**kwargs)

        if channels is not None and channels <= 0:
            raise ValueError("channels must be positive.")

        if r <= 0:
            raise ValueError("r must be a positive integer.")

        self.channels = channels
        self.r = int(r)
        self.activation = _resolve_activation(activation)
        self.activation_config = _serialize_activation(self.activation)

        self.pool = tf.keras.layers.GlobalAveragePooling2D(
            name="global_average_pooling",
        )
        self.reduce_dense = None
        self.activation_layer = None
        self.expand_dense = None

    def build(self, input_shape):
        input_channels = input_shape[-1]

        if input_channels is None:
            raise ValueError("The input channel dimension must be known.")

        input_channels = int(input_channels)

        if self.channels is not None and self.channels != input_channels:
            raise ValueError(
                "SqueezeExcite2D channels must match the input "
                f"channels: received {input_channels} and "
                f"{self.channels}."
            )

        self.channels = input_channels
        reduced_channels = max(self.channels // self.r, 1)

        self.reduce_dense = tf.keras.layers.Dense(
            reduced_channels,
            activation=None,
            kernel_initializer="he_normal",
            name="reduce",
        )

        if isinstance(self.activation, tf.keras.layers.Layer):
            self.activation_layer = self.activation
        else:
            self.activation_layer = tf.keras.layers.Activation(
                self.activation,
                name="activation",
            )

        self.expand_dense = tf.keras.layers.Dense(
            self.channels,
            activation="sigmoid",
            kernel_initializer="glorot_uniform",
            name="expand",
        )

        super().build(input_shape)

    def call(self, inputs):
        squeeze = self.pool(inputs)
        excitation = self.reduce_dense(squeeze)
        excitation = self.activation_layer(excitation)
        excitation = self.expand_dense(excitation)

        excitation = tf.reshape(
            excitation,
            [-1, 1, 1, self.channels],
        )

        excitation = tf.cast(excitation, inputs.dtype)

        return inputs * excitation

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "channels": self.channels,
                "r": self.r,
                "activation": self.activation_config,
            }
        )
        return config
