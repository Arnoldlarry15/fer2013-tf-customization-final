"""Tests for custom classification metrics."""

import pytest
import tensorflow as tf

from src.models.metrics import MacroF1, TopKAccuracy


def test_macro_f1_perfect_predictions():
    labels = tf.range(7)
    logits = tf.eye(7) * 5.0

    metric = MacroF1(num_classes=7)
    metric.update_state(labels, logits)

    assert metric.result().numpy() == pytest.approx(1.0)


def test_macro_f1_includes_absent_classes():
    labels = tf.constant([0, 1, 2, 3])
    logits = tf.eye(7)[:4] * 5.0

    metric = MacroF1(num_classes=7)
    metric.update_state(labels, logits)

    assert metric.result().numpy() == pytest.approx(4 / 7)


def test_macro_f1_accumulates_across_batches():
    metric = MacroF1(num_classes=7)

    metric.update_state(
        tf.constant([0, 1, 2]),
        tf.eye(7)[:3] * 5.0,
    )
    metric.update_state(
        tf.constant([3, 4, 5, 6]),
        tf.eye(7)[3:] * 5.0,
    )

    assert metric.result().numpy() == pytest.approx(1.0)


def test_macro_f1_reset_state():
    metric = MacroF1(num_classes=7)
    labels = tf.range(7)
    logits = tf.eye(7) * 5.0

    metric.update_state(labels, logits)
    assert metric.result().numpy() == pytest.approx(1.0)

    metric.reset_state()

    assert metric.result().numpy() == pytest.approx(0.0)


def test_macro_f1_with_sample_weights():
    metric = MacroF1(num_classes=7)

    labels = tf.constant([0, 1, 2])
    logits = tf.eye(7)[:3] * 5.0
    weights = tf.constant([1.0, 2.0, 3.0])

    metric.update_state(labels, logits, sample_weight=weights)

    assert metric.result().numpy() == pytest.approx(3.0 / 7.0)


def test_macro_f1_rejects_invalid_num_classes():
    with pytest.raises(ValueError):
        MacroF1(num_classes=1)


def test_top1_accuracy_perfect_predictions():
    labels = tf.range(7)
    logits = tf.eye(7) * 5.0

    metric = TopKAccuracy(k=1)
    metric.update_state(labels, logits)

    assert metric.result().numpy() == pytest.approx(1.0)


def test_top5_accuracy():
    labels = tf.constant([0, 1, 2])

    logits = tf.constant(
        [
            [1.0, 5.0, 4.0, 3.0, 2.0, 0.0, -1.0],
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0],
            [5.0, 4.0, 1.0, 3.0, 2.0, 0.0, -1.0],
        ]
    )

    metric = TopKAccuracy(k=5)
    metric.update_state(labels, logits)

    assert metric.result().numpy() == pytest.approx(1.0)


def test_top5_accuracy_rejects_wrong_predictions():
    labels = tf.constant([0])
    logits = tf.constant([[0.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]])

    metric = TopKAccuracy(k=5)
    metric.update_state(labels, logits)

    assert metric.result().numpy() == pytest.approx(0.0)


def test_topk_accuracy_rejects_invalid_k():
    with pytest.raises(ValueError):
        TopKAccuracy(k=0)


def test_macro_f1_serialization():
    original = MacroF1(num_classes=7)

    config = tf.keras.metrics.serialize(original)
    restored = tf.keras.metrics.deserialize(config)

    assert isinstance(restored, MacroF1)
    assert restored.num_classes == 7


def test_topk_accuracy_serialization():
    original = TopKAccuracy(k=5)

    config = tf.keras.metrics.serialize(original)
    restored = tf.keras.metrics.deserialize(config)

    assert isinstance(restored, TopKAccuracy)
    assert restored.k == 5
