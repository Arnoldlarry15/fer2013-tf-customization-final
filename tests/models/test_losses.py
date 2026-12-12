"""Tests for custom classification losses."""

import numpy as np
import pytest
import tensorflow as tf

from src.models.losses import (
    FocalLossMulticlass,
    LabelSmoothingCrossEntropy,
)


@pytest.fixture
def logits():
    return tf.constant(
        [
            [5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=tf.float32,
    )


@pytest.fixture
def labels():
    return tf.constant([0, 1, 2], dtype=tf.int32)


def test_label_smoothing_returns_finite_loss(logits, labels):
    loss_fn = LabelSmoothingCrossEntropy(
        num_classes=7,
        epsilon=0.1,
        reduction="none",
    )

    losses = loss_fn(labels, logits)

    assert losses.shape == (3,)
    assert np.all(np.isfinite(losses.numpy()))
    assert np.all(losses.numpy() >= 0)


def test_label_smoothing_zero_epsilon(logits, labels):
    loss_fn = LabelSmoothingCrossEntropy(
        num_classes=7,
        epsilon=0.0,
        reduction="none",
    )

    losses = loss_fn(labels, logits)

    expected = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=labels,
        logits=logits,
    )

    np.testing.assert_allclose(
        losses.numpy(),
        expected.numpy(),
        rtol=1e-5,
    )


def test_label_smoothing_rejects_invalid_epsilon():
    with pytest.raises(ValueError):
        LabelSmoothingCrossEntropy(epsilon=0.3)


def test_label_smoothing_rejects_negative_epsilon():
    with pytest.raises(ValueError):
        LabelSmoothingCrossEntropy(epsilon=-0.1)


def test_focal_loss_returns_finite_loss(logits, labels):
    loss_fn = FocalLossMulticlass(
        num_classes=7,
        gamma=2.0,
        reduction="none",
    )

    losses = loss_fn(labels, logits)

    assert losses.shape == (3,)
    assert np.all(np.isfinite(losses.numpy()))
    assert np.all(losses.numpy() >= 0)


def test_focal_loss_with_scalar_alpha(logits, labels):
    loss_fn = FocalLossMulticlass(
        num_classes=7,
        alpha=0.25,
        gamma=2.0,
        reduction="none",
    )

    losses = loss_fn(labels, logits)

    assert losses.shape == (3,)
    assert np.all(np.isfinite(losses.numpy()))


def test_focal_loss_with_class_weights(logits, labels):
    loss_fn = FocalLossMulticlass(
        num_classes=7,
        alpha=[1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0],
        gamma=2.0,
        reduction="none",
    )

    losses = loss_fn(labels, logits)

    assert losses.shape == (3,)
    assert np.all(np.isfinite(losses.numpy()))


def test_focal_loss_rejects_incorrect_alpha_length():
    with pytest.raises(ValueError):
        FocalLossMulticlass(
            num_classes=7,
            alpha=[1.0, 2.0, 3.0],
        )


def test_focal_loss_zero_gamma_matches_cross_entropy(logits, labels):
    loss_fn = FocalLossMulticlass(
        num_classes=7,
        gamma=0.0,
        reduction="none",
    )

    losses = loss_fn(labels, logits)

    expected = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=labels,
        logits=logits,
    )

    np.testing.assert_allclose(
        losses.numpy(),
        expected.numpy(),
        rtol=1e-5,
    )


def test_focal_loss_gradient_is_finite(logits, labels):
    loss_fn = FocalLossMulticlass(
        num_classes=7,
        gamma=2.0,
    )

    with tf.GradientTape() as tape:
        tape.watch(logits)
        loss = loss_fn(labels, logits)

    gradients = tape.gradient(loss, logits)

    assert gradients is not None
    assert np.all(np.isfinite(gradients.numpy()))


def test_label_smoothing_gradient_is_finite(logits, labels):
    loss_fn = LabelSmoothingCrossEntropy(
        num_classes=7,
        epsilon=0.1,
    )

    with tf.GradientTape() as tape:
        tape.watch(logits)
        loss = loss_fn(labels, logits)

    gradients = tape.gradient(loss, logits)

    assert gradients is not None
    assert np.all(np.isfinite(gradients.numpy()))


def test_label_smoothing_serialization():
    original = LabelSmoothingCrossEntropy(
        num_classes=7,
        epsilon=0.1,
    )

    config = tf.keras.losses.serialize(original)
    restored = tf.keras.losses.deserialize(config)

    assert isinstance(restored, LabelSmoothingCrossEntropy)
    assert restored.num_classes == 7
    assert restored.epsilon == pytest.approx(0.1)


def test_focal_loss_serialization():
    original = FocalLossMulticlass(
        num_classes=7,
        alpha=[1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        gamma=2.0,
    )

    config = tf.keras.losses.serialize(original)
    restored = tf.keras.losses.deserialize(config)

    assert isinstance(restored, FocalLossMulticlass)
    assert restored.num_classes == 7
    assert restored.gamma == pytest.approx(2.0)
