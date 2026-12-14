"""Two-stage MobileNetV2 transfer learning for FER-2013."""

import argparse
from datetime import datetime
from pathlib import Path

import tensorflow as tf

from src.config import load_config
from src.data.fer2013 import build_datasets
from src.models.metrics import MacroF1, TopKAccuracy
from src.models.transfer import (
    build_transfer_model,
    configure_fine_tuning,
)
from src.utils.seed import set_global_seed


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train FER-2013 using MobileNetV2 transfer learning."
    )

    parser.add_argument("--epochs-frozen", type=int, default=5)
    parser.add_argument("--epochs-finetune", type=int, default=5)
    parser.add_argument("--fine-tune-layers", type=int, default=30)

    parser.add_argument(
        "--head-learning-rate",
        type=float,
        default=0.001,
    )
    parser.add_argument(
        "--finetune-learning-rate",
        type=float,
        default=0.00001,
    )

    parser.add_argument("--patience", type=int, default=3)

    parser.add_argument(
        "--weights",
        choices=["imagenet", "none"],
        default="imagenet",
    )

    parser.add_argument("--no-augmentation", action="store_true")

    return parser.parse_args()


def compile_model(model, learning_rate, num_classes):
    """Compile the model with the project's classification metrics."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True,
        ),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(
                name="accuracy",
            ),
            MacroF1(num_classes=num_classes),
            TopKAccuracy(k=1),
            TopKAccuracy(k=5),
        ],
    )


def create_callbacks(checkpoint_path, log_path, patience):
    """Create callbacks for one training stage."""
    return [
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
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(log_path),
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]


def best_validation_f1(history):
    """Return the highest validation Macro-F1 recorded in a fit."""
    values = history.history.get("val_macro_f1", [])

    if not values:
        raise RuntimeError(
            "Training did not produce validation Macro-F1 values."
        )

    return max(float(value) for value in values)


def main():
    args = parse_args()

    if args.epochs_frozen < 1 or args.epochs_finetune < 1:
        raise ValueError("Both training stages require at least one epoch.")

    if args.fine_tune_layers < 1:
        raise ValueError("fine-tune-layers must be at least 1.")

    if args.head_learning_rate <= 0 or args.finetune_learning_rate <= 0:
        raise ValueError("Learning rates must be positive.")

    if args.patience < 1:
        raise ValueError("Patience must be at least 1.")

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

    run_name = (
        f"transfer_mobilenetv2_seed{seed}"
        f"_frozen{args.epochs_frozen}"
        f"_finetune{args.epochs_finetune}"
        f"_layers{args.fine_tune_layers}"
        f"_{'aug' if not args.no_augmentation else 'noaug'}"
        f"_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    )

    checkpoint_dir = Path("checkpoints")
    history_dir = Path("outputs") / "history"
    log_dir = Path("logs") / "tensorboard"

    for directory in (checkpoint_dir, history_dir, log_dir):
        directory.mkdir(parents=True, exist_ok=True)

    frozen_checkpoint = checkpoint_dir / f"{run_name}_frozen_best.keras"
    finetune_checkpoint = checkpoint_dir / f"{run_name}_finetune_best.keras"
    final_checkpoint = checkpoint_dir / f"{run_name}_best.keras"

    print(f"\nExperiment: {run_name}")

    print("\nLoading FER-2013 datasets...")
    datasets, class_counts = build_datasets(config)

    print("\nDataset distribution:")
    for split, counts in class_counts.items():
        print(f"{split}: {counts}")

    model, backbone = build_transfer_model(
        input_shape=input_shape,
        num_classes=num_classes,
        weights=None if args.weights == "none" else args.weights,
    )

    print("\nMobileNetV2 model summary:")
    model.summary()

    # ---------------------------------------------------------
    # Stage 1: frozen pretrained backbone
    # ---------------------------------------------------------
    print("\nSTAGE 1: Training classifier with frozen MobileNetV2.")

    compile_model(
        model,
        args.head_learning_rate,
        num_classes,
    )

    frozen_history = model.fit(
        datasets["train"],
        validation_data=datasets["validation"],
        epochs=args.epochs_frozen,
        callbacks=create_callbacks(
            frozen_checkpoint,
            log_dir / f"{run_name}_frozen",
            args.patience,
        ),
        verbose=1,
    )

    frozen_best_f1 = best_validation_f1(frozen_history)

    print(f"\nBest frozen-stage validation Macro-F1: {frozen_best_f1:.4f}")

    # ---------------------------------------------------------
    # Stage 2: fine-tune final backbone layers
    # ---------------------------------------------------------
    print("\nSTAGE 2: Fine-tuning MobileNetV2.")

    trainable_count = configure_fine_tuning(
        backbone,
        trainable_layers=args.fine_tune_layers,
    )

    print(f"Trainable backbone layers: {trainable_count}")

    compile_model(
        model,
        args.finetune_learning_rate,
        num_classes,
    )

    finetune_history = model.fit(
        datasets["train"],
        validation_data=datasets["validation"],
        epochs=args.epochs_finetune,
        callbacks=create_callbacks(
            finetune_checkpoint,
            log_dir / f"{run_name}_finetune",
            args.patience,
        ),
        verbose=1,
    )

    finetune_best_f1 = best_validation_f1(finetune_history)

    print(
        f"\nBest fine-tuning validation Macro-F1: "
        f"{finetune_best_f1:.4f}"
    )

    # Select the stage with the better validation result.
    if finetune_best_f1 >= frozen_best_f1:
        selected_checkpoint = finetune_checkpoint
        selected_stage = "fine-tuned"
    else:
        selected_checkpoint = frozen_checkpoint
        selected_stage = "frozen"

    print(f"\nSelected stage: {selected_stage}")
    print(f"Selected checkpoint: {selected_checkpoint}")

    best_model = tf.keras.models.load_model(
        selected_checkpoint,
        compile=False,
    )

    best_model.save(final_checkpoint)

    print("\nEvaluating selected model on PublicTest...")

    compile_model(
        best_model,
        args.finetune_learning_rate,
        num_classes,
    )

    public_results = best_model.evaluate(
        datasets["public_test"],
        return_dict=True,
        verbose=1,
    )

    print("\nPublicTest results:")
    for metric, value in public_results.items():
        print(f"{metric}: {value:.4f}")

    print("\nTransfer learning complete.")
    print(f"Experiment: {run_name}")
    print(f"Selected stage: {selected_stage}")
    print(f"Frozen validation Macro-F1: {frozen_best_f1:.4f}")
    print(f"Fine-tuned validation Macro-F1: {finetune_best_f1:.4f}")
    print(f"Final checkpoint: {final_checkpoint}")
    print(f"Batch size: {batch_size}")


if __name__ == "__main__":
    main()