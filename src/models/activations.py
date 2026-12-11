
"""Custom activation layers for the FER-2013 project."""

import math

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="FER2013")
class Swish(tf.keras.layers.Layer):
    """Swish activation with optional learnable beta.

    Computes:

        f(x) = x * sigmoid(beta * x)

    When learnable_beta=True, beta is parameterized as:

        beta = exp(log_beta)

    This keeps beta positive during training.
    """

    def __init__(
        self,
        learnable_beta: bool = False,
        beta_init: float = 1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if beta_init <= 0:
            raise ValueError("beta_init must be greater than zero.")

        self.learnable_beta = bool(learnable_beta)
        self.beta_init = float(beta_init)
        self.log_beta = None

    def build(self, input_shape):
        if self.learnable_beta:
            self.log_beta = self.add_weight(
                name="log_beta",
                shape=(),
                initializer=tf.keras.initializers.Constant(
                    math.log(self.beta_init)
                ),
                trainable=True,
            )

        super().build(input_shape)

    def call(self, inputs):
        if self.learnable_beta:
            beta = tf.exp(self.log_beta)
            beta = tf.cast(beta, inputs.dtype)
        else:
            beta = tf.cast(self.beta_init, inputs.dtype)

        return inputs * tf.math.sigmoid(beta * inputs)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "learnable_beta": self.learnable_beta,
                "beta_init": self.beta_init,
            }
        )
        return config


@tf.custom_gradient
def _hard_swish_with_gradient(inputs):
    """HardSwish operation with an explicitly defined gradient.

    Forward:

        f(x) = x * ReLU6(x + 3) / 6

    Backward:

        f'(x) = 0             when x <= -3
        f'(x) = x / 3 + 0.5   when -3 < x < 3
        f'(x) = 1             when x >= 3
    """

    relu6 = tf.nn.relu6(inputs + 3.0)
    outputs = inputs * relu6 / 6.0

    def grad(upstream_gradient):
        local_gradient = tf.where(
            inputs <= -3.0,
            tf.zeros_like(inputs),
            tf.where(
                inputs >= 3.0,
                tf.ones_like(inputs),
                inputs / 3.0 + 0.5,
            ),
        )

        return upstream_gradient * local_gradient

    return outputs, grad


@tf.keras.utils.register_keras_serializable(package="FER2013")
class HardSwish(tf.keras.layers.Layer):
    """HardSwish activation implemented with a custom gradient."""

    def call(self, inputs):
        return _hard_swish_with_gradient(inputs)
