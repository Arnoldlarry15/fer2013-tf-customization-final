"""Configurable FER-2013 CNN training entry point."""

import argparse
from datetime import datetime
from pathlib import Path

import tensorflow as tf

from src.config import load_config
from src.data.fer2013 import build_datasets
from src.models.architectures import (
    build_baseline_cnn,
    build_custom_cnn,
)
from src.models.losses import (
    FocalLossMulticlass,
    LabelSmoothingCrossEntropy,
)
from src.models.metrics import MacroF1, TopKAccuracy
from src.utils.seed import set_global_seed


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train FER-2013 CNN models."
    )

    parser.add_argument(
        "--model",
        choices=["baseline", "custom"],
        default="baseline",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--loss",
        choices=["cross_entropy", "label_smoothing", "focal"],
        default="cross_entropy",
    )
    parser.add_argument(
        "--activation",
        choices=["relu", "swish", "hard_swish"],
        default="swish",
    )
    parser.add_argument("--learnable-beta", action="store_true")
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--no-se", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--patience", type=int, default=7)

    return parser.parse_args()


def build_loss(loss_name, num_classes):
    """Create the selected classification loss."""

    if loss_name == "label_smoothing":
        return LabelSmoothingCrossEntropy(
            num_classes=num_classes,
            epsilon=0.1,
        )

    if loss_name == "focal":
        return FocalLossMulticlass(
            num_classes=num_classes,
            gamma=2.0,
        )

    return tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True,
    )


def build_model(args, input_shape, num_classes):
    """Build the requested baseline or custom CNN."""

    if args.model == "baseline":
        return build_baseline_cnn(
            input_shape=input_shape,
            num_classes=num_classes,
        )

    return build_custom_cnn(
        input_shape=input_shape,
        num_classes=num_classes,
        activation=args.activation,
        learnable_beta=args.learnable_beta,
        use_residual=not args.no_residual,
        use_se=not args.no_se,
    )


def build_run_name(args, seed, batch_size):
    """Create a unique name that identifies the experiment configuration."""

    # The baseline architecture always uses ReLU.
    effective_activation = (
        args.activation if args.model == "custom" else "relu"
    )

    parts = [
        args.model,
        args.loss,
        effective_activation,
    ]

    if args.model == "custom":
        if effective_activation == "swish":
            beta_setting = (
                "learnable-beta"
                if args.learnable_beta
                else "fixed-beta"
            )
            parts.append(beta_setting)

        parts.append(
            "residual" if not args.no_residual else "no-residual"
        )
        parts.append("se" if not args.no_se else "no-se")

    parts.extend(
        [
            "aug" if not args.no_augmentation else "noaug",
            f"epochs{args.epochs}",
            f"lr{args.learning_rate:g}",
            f"batch{batch_size}",
            f"seed{seed}",
            f"patience{args.patience}",
        ]
    )

    # A timestamp prevents repeated runs of the same configuration
    # from overwriting earlier checkpoints, logs, or training history.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    parts.append(timestamp)

    return "_".join(parts)


def main():
    args = parse_args()

    if args.epochs < 1:
        raise ValueError("epochs must be at least 1.")

    if args.learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if args.patience < 1:
        raise ValueError("patience must be at least 1.")

    config = load_config()

    seed = config["project"].get("seed", 42)

    set_global_seed(
        seed,
        deterministic=config["training"].get("deterministic", True),
    )

    if args.no_augmentation:
        config["augmentation"]["enabled"] = False

    input_shape = (
        config["data"]["image_height"],
        config["data"]["image_width"],
        config["data"]["channels"],
    )

    num_classes = config["data"]["num_classes"]
    batch_size = config["training"]["batch_size"]

    run_name = build_run_name(
        args=args,
        seed=seed,
        batch_size=batch_size,
    )

    print(f"\nExperiment: {run_name}")

    print("\nLoading FER-2013 datasets...")
    datasets, class_counts = build_datasets(config)

    print("\nDataset distribution:")
    for split, counts in class_counts.items():
        print(f"{split}: {counts}")

    model = build_model(
        args=args,
        input_shape=input_shape,
        num_classes=num_classes,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=args.learning_rate,
        ),
        loss=build_loss(args.loss, num_classes),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(
                name="accuracy",
            ),
            MacroF1(num_classes=num_classes),
            TopKAccuracy(k=1),
            TopKAccuracy(k=5),
        ],
    )

    checkpoint_dir = Path("checkpoints")
    log_dir = Path("logs") / "tensorboard"
    history_dir = Path("outputs") / "history"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f"{run_name}_best.keras"
    final_path = checkpoint_dir / f"{run_name}_final.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(log_dir / run_name),
        ),
        tf.keras.callbacks.CSVLogger(
            str(history_dir / f"{run_name}.csv"),
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]

    print("\nModel summary:")
    model.summary()

    print("\nStarting training...")

    history = model.fit(
        datasets["train"],
        validation_data=datasets["validation"],
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # Load the best validation checkpoint when one was produced.
    # Custom metrics and losses are provided for deserialization.
    if checkpoint_path.exists():
        print("\nLoading best validation checkpoint...")

        model = tf.keras.models.load_model(
            checkpoint_path,
            custom_objects={
                "MacroF1": MacroF1,
                "TopKAccuracy": TopKAccuracy,
                "LabelSmoothingCrossEntropy": LabelSmoothingCrossEntropy,
                "FocalLossMulticlass": FocalLossMulticlass,
            },
        )
    else:
        print(
            "\nWARNING: No best checkpoint was created. "
            "Saving the current model weights instead."
        )

    model.save(final_path)

    print("\nEvaluating on the public test partition...")

    public_results = model.evaluate(
        datasets["public_test"],
        return_dict=True,
        verbose=1,
    )

    print("\nPublic test results:")
    for metric, value in public_results.items():
        print(f"{metric}: {value:.4f}")

    print("\nTraining complete.")
    print(f"Experiment: {run_name}")
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Final model: {final_path}")
    print(f"Training epochs completed: {len(history.epoch)}")


if __name__ == "__main__":
    main()
