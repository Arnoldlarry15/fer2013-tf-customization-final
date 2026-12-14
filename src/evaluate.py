"""Standalone evaluation of saved FER-2013 models."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.config import load_config
from src.data.fer2013 import build_datasets
from src.models import (
    FocalLossMulticlass,
    HardSwish,
    LabelSmoothingCrossEntropy,
    MacroF1,
    ResidualConv,
    SqueezeExcite2D,
    Swish,
    TopKAccuracy,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved FER-2013 model on PublicTest."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a saved .keras model checkpoint.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/evaluation",
    )

    return parser.parse_args()


def load_model(checkpoint_path):
    """Load a saved model with the project's custom components."""
    custom_objects = {
        "FocalLossMulticlass": FocalLossMulticlass,
        "HardSwish": HardSwish,
        "LabelSmoothingCrossEntropy": LabelSmoothingCrossEntropy,
        "MacroF1": MacroF1,
        "ResidualConv": ResidualConv,
        "SqueezeExcite2D": SqueezeExcite2D,
        "Swish": Swish,
        "TopKAccuracy": TopKAccuracy,
    }

    return tf.keras.models.load_model(
        checkpoint_path,
        custom_objects=custom_objects,
        compile=False,
    )


def main():
    args = parse_args()

    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    output_dir = Path(args.output_dir)

    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = load_config()

    print("\nLoading FER-2013 datasets...")
    datasets, class_counts = build_datasets(config)

    print("\nPublicTest class distribution:")
    print(class_counts["public_test"])

    print(f"\nLoading model: {checkpoint_path}")

    model = load_model(checkpoint_path)

    num_classes = config["data"]["num_classes"]
    labels = config["labels"]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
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

    print("\nEvaluating on PublicTest...")

    evaluation_results = model.evaluate(
        datasets["public_test"],
        return_dict=True,
        verbose=1,
    )

    print("\nCollecting predictions...")

    true_labels = np.concatenate(
        [
            batch_labels.numpy().reshape(-1)
            for _, batch_labels in datasets["public_test"]
        ]
    )

    logits = model.predict(
        datasets["public_test"],
        verbose=1,
    )

    predicted_labels = np.argmax(
        logits,
        axis=1,
    )

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(num_classes)),
    )

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(num_classes)),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    print("\nPublicTest evaluation:")
    for metric, value in evaluation_results.items():
        print(f"{metric}: {value:.4f}")

    print("\nPer-class classification report:")
    print(
        classification_report(
            true_labels,
            predicted_labels,
            labels=list(range(num_classes)),
            target_names=labels,
            zero_division=0,
        )
    )

    confusion_path = output_dir / "confusion_matrix.csv"
    report_path = output_dir / "classification_report.json"
    metrics_path = output_dir / "evaluation_metrics.json"

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    ).to_csv(confusion_path)

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    results = {
        "checkpoint": str(checkpoint_path),
        "evaluation_partition": "PublicTest",
        "sample_count": int(len(true_labels)),
        "metrics": {
            key: float(value)
            for key, value in evaluation_results.items()
        },
    }

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=2,
        )

    print("\nEvaluation artifacts saved:")
    print(f"Confusion matrix: {confusion_path}")
    print(f"Classification report: {report_path}")
    print(f"Evaluation metrics: {metrics_path}")


if __name__ == "__main__":
    main()