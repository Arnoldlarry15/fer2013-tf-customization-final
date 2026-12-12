"""Custom classification metrics for FER-2013."""

from __future__ import annotations

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="FER2013")
class MacroF1(tf.keras.metrics.Metric):
    """Streaming macro F1 score calculated from a confusion matrix."""

    def __init__(
        self,
        num_classes: int = 7,
        name: str = "macro_f1",
        dtype: tf.dtypes.DType = tf.float32,
        **kwargs,
    ) -> None:
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        super().__init__(name=name, dtype=dtype, **kwargs)

        self.num_classes = num_classes

        self.confusion_matrix = self.add_weight(
            name="confusion_matrix",
            shape=(num_classes, num_classes),
            initializer="zeros",
            dtype=self.dtype,
        )

    def update_state(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        sample_weight: tf.Tensor | None = None,
    ) -> None:
        """Accumulate classification counts across batches."""
        labels = tf.cast(tf.reshape(y_true, [-1]), tf.int32)

        predictions = tf.argmax(
            y_pred,
            axis=-1,
            output_type=tf.int32,
        )
        predictions = tf.reshape(predictions, [-1])

        weights = None

        if sample_weight is not None:
            weights = tf.cast(
                tf.reshape(sample_weight, [-1]),
                self.dtype,
            )

        batch_confusion_matrix = tf.math.confusion_matrix(
            labels,
            predictions,
            num_classes=self.num_classes,
            weights=weights,
            dtype=self.dtype,
        )

        self.confusion_matrix.assign_add(batch_confusion_matrix)

    def result(self) -> tf.Tensor:
        """Calculate the macro-averaged F1 score."""
        true_positives = tf.linalg.diag_part(self.confusion_matrix)

        false_positives = tf.reduce_sum(self.confusion_matrix, axis=0) - true_positives

        false_negatives = tf.reduce_sum(self.confusion_matrix, axis=1) - true_positives

        denominator = 2.0 * true_positives + false_positives + false_negatives

        class_f1_scores = tf.math.divide_no_nan(
            2.0 * true_positives,
            denominator,
        )

        return tf.reduce_mean(class_f1_scores)

    def reset_state(self) -> None:
        """Reset accumulated classification counts."""
        self.confusion_matrix.assign(tf.zeros_like(self.confusion_matrix))

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "num_classes": self.num_classes,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="FER2013")
class TopKAccuracy(tf.keras.metrics.SparseTopKCategoricalAccuracy):
    """Sparse-label top-k categorical accuracy."""

    def __init__(
        self,
        k: int = 1,
        name: str | None = None,
        dtype: tf.dtypes.DType = tf.float32,
        **kwargs,
    ) -> None:
        if k < 1:
            raise ValueError("k must be at least 1.")

        super().__init__(
            k=k,
            name=name or f"top_{k}_accuracy",
            dtype=dtype,
            **kwargs,
        )

        self.k = k
