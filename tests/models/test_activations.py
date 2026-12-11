
"""Tests for custom activation layers."""

import numpy as np
import pytest
import tensorflow as tf

from src.models.activations import HardSwish, Swish


def test_swish_forward_pass():
    """Swish should match x * sigmoid(x) when beta is one."""

    inputs = tf.constant([-2.0, -1.0, 0.0, 1.0, 2.0])

    layer = Swish()
    outputs = layer(inputs)

    expected = inputs * tf.math.sigmoid(inputs)

    np.testing.assert_allclose(
        outputs.numpy(),
        expected.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_swish_custom_beta():
    """Swish should respect a non-default beta initialization."""

    inputs = tf.constant([-1.0, 0.0, 1.0])

    layer = Swish(beta_init=2.0)
    outputs = layer(inputs)

    expected = inputs * tf.math.sigmoid(2.0 * inputs)

    np.testing.assert_allclose(
        outputs.numpy(),
        expected.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_swish_learnable_beta():
    """Learnable beta should create a trainable log_beta parameter."""

    inputs = tf.constant([-2.0, -1.0, 1.0, 2.0])

    layer = Swish(learnable_beta=True, beta_init=1.0)

    with tf.GradientTape() as tape:
        outputs = layer(inputs)
        loss = tf.reduce_sum(outputs)

    gradients = tape.gradient(loss, layer.trainable_variables)

    assert len(layer.trainable_variables) == 1
    assert layer.trainable_variables[0].name.endswith("log_beta:0")
    assert gradients[0] is not None
    assert bool(tf.reduce_all(tf.math.is_finite(gradients[0])).numpy())


def test_swish_gradient_flow():
    """Swish should produce finite gradients with respect to its input."""

    inputs = tf.Variable([-2.0, -1.0, 0.0, 1.0, 2.0])

    with tf.GradientTape() as tape:
        outputs = Swish()(inputs)
        loss = tf.reduce_sum(outputs)

    gradients = tape.gradient(loss, inputs)

    assert gradients is not None
    assert bool(tf.reduce_all(tf.math.is_finite(gradients)).numpy())


def test_swish_rejects_nonpositive_beta():
    """Beta initialization must be positive."""

    with pytest.raises(ValueError):
        Swish(beta_init=0.0)

    with pytest.raises(ValueError):
        Swish(beta_init=-1.0)


def test_hard_swish_forward_pass():
    """HardSwish should match its piecewise mathematical definition."""

    inputs = tf.constant(
        [-4.0, -3.0, -1.0, 0.0, 1.0, 3.0, 4.0]
    )

    outputs = HardSwish()(inputs)

    expected = tf.constant(
        [0.0, 0.0, -1.0 / 3.0, 0.0, 2.0 / 3.0, 3.0, 4.0]
    )

    np.testing.assert_allclose(
        outputs.numpy(),
        expected.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_hard_swish_gradient():
    """HardSwish should produce the expected piecewise gradient."""

    inputs = tf.Variable([-4.0, -2.0, 0.0, 2.0, 4.0])

    with tf.GradientTape() as tape:
        outputs = HardSwish()(inputs)
        loss = tf.reduce_sum(outputs)

    gradients = tape.gradient(loss, inputs)

    expected = tf.constant(
        [0.0, 0.5 - 2.0 / 3.0, 0.5, 0.5 + 2.0 / 3.0, 1.0]
    )

    assert gradients is not None

    np.testing.assert_allclose(
        gradients.numpy(),
        expected.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_hard_swish_gradient_is_finite():
    """HardSwish gradients should remain finite across its input range."""

    inputs = tf.Variable(tf.linspace(-10.0, 10.0, 101))

    with tf.GradientTape() as tape:
        outputs = HardSwish()(inputs)
        loss = tf.reduce_sum(outputs)

    gradients = tape.gradient(loss, inputs)

    assert gradients is not None
    assert bool(tf.reduce_all(tf.math.is_finite(gradients)).numpy())


@pytest.mark.parametrize(
    "layer",
    [
        Swish(),
        Swish(learnable_beta=True, beta_init=1.5),
        HardSwish(),
    ],
)
def test_activation_serialization(layer):
    """Activation layers should survive Keras serialization."""

    serialized = tf.keras.layers.serialize(layer)
    restored = tf.keras.layers.deserialize(serialized)

    assert isinstance(restored, layer.__class__)
    assert restored.get_config() == layer.get_config()


def test_learnable_swish_weight_round_trip():
    """Learnable beta should survive weight copying after deserialization."""

    inputs = tf.constant([-1.0, 0.0, 1.0])

    original = Swish(learnable_beta=True, beta_init=1.5)
    original_outputs = original(inputs)

    serialized = tf.keras.layers.serialize(original)
    restored = tf.keras.layers.deserialize(serialized)
    restored(inputs)

    restored.set_weights(original.get_weights())

    restored_outputs = restored(inputs)

    np.testing.assert_allclose(
        original_outputs.numpy(),
        restored_outputs.numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
