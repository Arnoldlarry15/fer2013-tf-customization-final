
"""Tests for custom convolutional and attention layers."""

import numpy as np
import pytest
import tensorflow as tf

from src.models.layers import ResidualConv, SqueezeExcite2D


@pytest.mark.parametrize(
    "input_shape",
    [
        (2, 48, 48, 1),
        (2, 24, 24, 16),
        (2, 12, 12, 32),
    ],
)
def test_residual_conv_preserves_input_shape(input_shape):
    """ResidualConv must preserve spatial dimensions and channels."""

    inputs = tf.random.normal(input_shape)
    outputs = ResidualConv()(inputs, training=False)

    assert outputs.shape == inputs.shape


def test_residual_conv_has_trainable_log_alpha():
    """ResidualConv should create a trainable log_alpha parameter."""

    inputs = tf.random.normal((2, 16, 16, 8))
    layer = ResidualConv(alpha_init=0.5)

    layer(inputs, training=False)

    assert layer.log_alpha is not None
    assert layer.log_alpha.trainable

    np.testing.assert_allclose(
        tf.exp(layer.log_alpha).numpy(),
        0.5,
        rtol=1e-6,
    )


def test_residual_conv_gradient_flow():
    """ResidualConv should produce finite input and parameter gradients."""

    inputs = tf.Variable(tf.random.normal((2, 16, 16, 8)))
    layer = ResidualConv(dropout_rate=0.1)

    with tf.GradientTape() as tape:
        outputs = layer(inputs, training=True)
        loss = tf.reduce_mean(tf.square(outputs))

    variables = [inputs] + layer.trainable_variables
    gradients = tape.gradient(loss, variables)

    assert gradients
    assert all(gradient is not None for gradient in gradients)

    for gradient in gradients:
        assert bool(
            tf.reduce_all(tf.math.is_finite(gradient)).numpy()
        )


def test_residual_conv_rejects_channel_mismatch():
    """ResidualConv must reject a requested channel count that changes shape."""

    inputs = tf.random.normal((2, 16, 16, 8))
    layer = ResidualConv(channels=16)

    with pytest.raises(ValueError, match="preserve channels"):
        layer(inputs)


@pytest.mark.parametrize(
    "input_shape",
    [
        (2, 48, 48, 1),
        (2, 24, 24, 16),
        (2, 12, 12, 32),
    ],
)
def test_squeeze_excite_preserves_input_shape(input_shape):
    """SqueezeExcite2D must preserve the complete input shape."""

    inputs = tf.random.normal(input_shape)
    outputs = SqueezeExcite2D()(inputs)

    assert outputs.shape == inputs.shape


def test_squeeze_excite_output_is_finite():
    """SqueezeExcite2D should produce finite output values."""

    inputs = tf.random.normal((2, 16, 16, 32))
    outputs = SqueezeExcite2D(channels=32, r=16)(inputs)

    assert bool(tf.reduce_all(tf.math.is_finite(outputs)).numpy())


def test_squeeze_excite_gradient_flow():
    """SqueezeExcite2D should allow gradients through its inputs and weights."""

    inputs = tf.Variable(tf.random.normal((2, 16, 16, 32)))
    layer = SqueezeExcite2D(channels=32)

    with tf.GradientTape() as tape:
        outputs = layer(inputs)
        loss = tf.reduce_mean(tf.square(outputs))

    variables = [inputs] + layer.trainable_variables
    gradients = tape.gradient(loss, variables)

    assert gradients
    assert all(gradient is not None for gradient in gradients)

    for gradient in gradients:
        assert bool(
            tf.reduce_all(tf.math.is_finite(gradient)).numpy()
        )


def test_squeeze_excite_rejects_channel_mismatch():
    """SqueezeExcite2D must reject an incorrect channel count."""

    inputs = tf.random.normal((2, 16, 16, 8))
    layer = SqueezeExcite2D(channels=16)

    with pytest.raises(ValueError, match="channels must match"):
        layer(inputs)


@pytest.mark.parametrize(
    "layer",
    [
        ResidualConv(channels=16, dropout_rate=0.1),
        SqueezeExcite2D(channels=16, r=4),
    ],
)
def test_custom_layer_serialization(layer):
    """Custom layers should survive Keras config serialization."""

    serialized = tf.keras.layers.serialize(layer)
    restored = tf.keras.layers.deserialize(serialized)

    assert isinstance(restored, layer.__class__)
    assert restored.get_config() == layer.get_config()


@pytest.mark.parametrize(
    "layer_class",
    [ResidualConv, SqueezeExcite2D],
)
def test_custom_layer_weight_round_trip(layer_class):
    """Custom layer weights should survive serialization and restoration."""

    inputs = tf.random.normal((2, 16, 16, 16))

    original = layer_class(channels=16)
    original_outputs = original(inputs, training=False)

    serialized = tf.keras.layers.serialize(original)
    restored = tf.keras.layers.deserialize(serialized)

    restored(inputs, training=False)
    restored.set_weights(original.get_weights())

    restored_outputs = restored(inputs, training=False)

    np.testing.assert_allclose(
        original_outputs.numpy(),
        restored_outputs.numpy(),
        rtol=1e-5,
        atol=1e-5,
    )
