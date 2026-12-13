"""Custom classification losses for FER-2013."""

from __future__ import annotations

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="FER2013")
class LabelSmoothingCrossEntropy(tf.keras.losses.Loss):
    """Sparse-label cross-entropy with label smoothing.

    Expects raw logits and integer class labels.
    """

    def __init__(
        self,
        num_classes: int = 7,
        epsilon: float = 0.1,
        name: str = "label_smoothing_cross_entropy",
        reduction: str = "sum_over_batch_size",
    ) -> None:
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        if not 0.0 <= epsilon <= 0.2:
            raise ValueError("epsilon must be between 0.0 and 0.2.")

        super().__init__(name=name, reduction=reduction)

        self.num_classes = num_classes
        self.epsilon = epsilon

    def call(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
    ) -> tf.Tensor:
        """Calculate smoothed cross-entropy from logits."""
        labels = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        logits = tf.cast(y_pred, tf.float32)

        targets = tf.one_hot(
            labels,
            depth=self.num_classes,
            dtype=tf.float32,
        )

        smoothed_targets = (
            targets * (1.0 - self.epsilon) + self.epsilon / self.num_classes
        )

        return tf.nn.softmax_cross_entropy_with_logits(
            labels=smoothed_targets,
            logits=logits,
        )

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "num_classes": self.num_classes,
                "epsilon": self.epsilon,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="FER2013")
class FocalLossMulticlass(tf.keras.losses.Loss):
    """Multiclass focal loss for sparse labels and raw logits.

    Args:
        num_classes: Number of target classes.
        alpha: Optional scalar class weight or per-class weights.
        gamma: Focusing parameter. Higher values emphasize harder examples.
    """

    def __init__(
        self,
        num_classes: int = 7,
        alpha: float | list[float] | tuple[float, ...] | None = None,
        gamma: float = 2.0,
        name: str = "focal_loss_multiclass",
        reduction: str = "sum_over_batch_size",
    ) -> None:
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        if gamma < 0.0:
            raise ValueError("gamma must be non-negative.")

        if alpha is not None:
            alpha_tensor = tf.convert_to_tensor(alpha, dtype=tf.float32)

            if alpha_tensor.shape.rank not in (0, 1):
                raise ValueError("alpha must be a scalar or one-dimensional.")

            if (
                alpha_tensor.shape.rank == 1
                and alpha_tensor.shape[0] is not None
                and alpha_tensor.shape[0] != num_classes
            ):
                raise ValueError(
                    "A per-class alpha must contain one weight for each class."
                )

        super().__init__(name=name, reduction=reduction)

        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma

    def call(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
    ) -> tf.Tensor:
        """Calculate numerically stable multiclass focal loss."""
        labels = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        logits = tf.cast(y_pred, tf.float32)

        log_probabilities = tf.nn.log_softmax(logits, axis=-1)
        probabilities = tf.exp(log_probabilities)

        targets = tf.one_hot(
            labels,
            depth=self.num_classes,
            dtype=tf.float32,
        )

        true_class_probabilities = tf.reduce_sum(
            targets * probabilities,
            axis=-1,
        )

        true_class_log_probabilities = tf.reduce_sum(
            targets * log_probabilities,
            axis=-1,
        )

        focal_factor = tf.pow(
            1.0 - true_class_probabilities,
            self.gamma,
        )

        loss = -focal_factor * true_class_log_probabilities

        if self.alpha is not None:
            alpha_tensor = tf.convert_to_tensor(
                self.alpha,
                dtype=tf.float32,
            )

            if alpha_tensor.shape.rank == 0:
                alpha_weights = alpha_tensor
            else:
                alpha_weights = tf.gather(alpha_tensor, labels)

            loss = loss * alpha_weights

        return loss

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "num_classes": self.num_classes,
                "alpha": self.alpha,
                "gamma": self.gamma,
            }
        )
        return config
