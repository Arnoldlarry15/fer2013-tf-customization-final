import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from src.data.fer2013 import (
    EMOTION_LABELS,
    build_datasets,
    get_class_counts,
    load_fer2013_csv,
    make_dataset,
    parse_pixel_string,
)


def make_pixel_string(value=128):
    """Create a valid FER-2013 pixel string."""
    return " ".join([str(value)] * (48 * 48))


def make_csv(path, training_per_class=5):
    """Create a small synthetic FER-2013 CSV for testing."""
    rows = []

    for emotion in range(7):
        for _ in range(training_per_class):
            rows.append(
                {
                    "emotion": emotion,
                    "pixels": make_pixel_string(emotion * 30),
                    "Usage": "Training",
                }
            )

    for partition in ("PublicTest", "PrivateTest"):
        for emotion in range(7):
            rows.append(
                {
                    "emotion": emotion,
                    "pixels": make_pixel_string(emotion * 30),
                    "Usage": partition,
                }
            )

    pd.DataFrame(rows).to_csv(path, index=False)


def test_parse_pixel_string_returns_correct_image():
    image = parse_pixel_string(make_pixel_string(128))

    assert image.shape == (48, 48, 1)
    assert image.dtype == np.float32
    assert np.all(image == 128)


def test_parse_pixel_string_rejects_wrong_pixel_count():
    with pytest.raises(ValueError, match="Expected 2304 pixels"):
        parse_pixel_string("1 2 3")


@pytest.mark.parametrize(
    "pixel_value",
    [-1, 256],
)
def test_parse_pixel_string_rejects_out_of_range_values(pixel_value):
    with pytest.raises(ValueError, match="between 0 and 255"):
        parse_pixel_string(make_pixel_string(pixel_value))


def test_parse_pixel_string_rejects_non_finite_values():
    pixels = ["128"] * (48 * 48)
    pixels[0] = "nan"

    with pytest.raises(ValueError, match="non-finite"):
        parse_pixel_string(" ".join(pixels))


def test_load_csv_preserves_partitions_and_normalizes(tmp_path):
    csv_path = tmp_path / "fer2013.csv"
    make_csv(csv_path)

    partitions = load_fer2013_csv(csv_path)

    assert set(partitions) == {
        "Training",
        "PublicTest",
        "PrivateTest",
    }

    assert partitions["Training"]["images"].shape == (35, 48, 48, 1)

    assert partitions["PublicTest"]["images"].shape == (7, 48, 48, 1)

    assert partitions["PrivateTest"]["images"].shape == (7, 48, 48, 1)

    images = partitions["Training"]["images"]

    assert images.dtype == np.float32
    assert images.min() >= 0.0
    assert images.max() <= 1.0

    assert np.isclose(images[0, 0, 0, 0], 0.0)


def test_load_csv_can_disable_normalization(tmp_path):
    csv_path = tmp_path / "fer2013.csv"
    make_csv(csv_path)

    partitions = load_fer2013_csv(
        csv_path,
        normalize=False,
    )

    images = partitions["Training"]["images"]

    assert images.dtype == np.float32
    assert images.max() == 180.0


def test_load_csv_rejects_missing_columns(tmp_path):
    csv_path = tmp_path / "invalid.csv"

    pd.DataFrame(
        {
            "emotion": [0],
            "pixels": [make_pixel_string()],
        }
    ).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="Missing CSV columns"):
        load_fer2013_csv(csv_path)


def test_load_csv_rejects_unknown_partitions(tmp_path):
    csv_path = tmp_path / "invalid.csv"

    pd.DataFrame(
        {
            "emotion": [0],
            "pixels": [make_pixel_string()],
            "Usage": ["Unknown"],
        }
    ).to_csv(csv_path, index=False)

    with pytest.raises(
        ValueError,
        match="Unexpected dataset partitions",
    ):
        load_fer2013_csv(csv_path)


def test_load_csv_rejects_invalid_emotion_labels(tmp_path):
    csv_path = tmp_path / "invalid.csv"

    pd.DataFrame(
        {
            "emotion": [7],
            "pixels": [make_pixel_string()],
            "Usage": ["Training"],
        }
    ).to_csv(csv_path, index=False)

    with pytest.raises(
        ValueError,
        match="Emotion labels must be integers",
    ):
        load_fer2013_csv(csv_path)


def test_get_class_counts_returns_all_seven_classes():
    labels = np.array([0, 0, 1, 3, 6, 6])

    counts = get_class_counts(labels)

    assert list(counts.keys()) == EMOTION_LABELS
    assert counts["angry"] == 2
    assert counts["disgust"] == 1
    assert counts["fear"] == 0
    assert counts["happy"] == 1
    assert counts["sad"] == 0
    assert counts["surprise"] == 0
    assert counts["neutral"] == 2


def test_make_dataset_batches_without_augmentation():
    config = {
        "pipeline": {
            "cache_mode": "off",
            "prefetch": False,
        },
        "training": {
            "batch_size": 2,
            "shuffle_buffer": 10,
            "seed": 42,
            "deterministic": True,
        },
        "augmentation": {
            "enabled": False,
        },
    }

    images = np.zeros((4, 48, 48, 1), dtype=np.float32)
    labels = np.array([0, 1, 2, 3], dtype=np.int64)

    dataset = make_dataset(
        images,
        labels,
        config,
        name="test",
    )

    batches = list(dataset)

    assert len(batches) == 2
    assert batches[0][0].shape == (2, 48, 48, 1)
    assert batches[0][1].shape == (2,)
    assert batches[0][0].dtype == tf.float32


def test_build_datasets_creates_four_partitions(tmp_path):
    csv_path = tmp_path / "fer2013.csv"
    make_csv(csv_path)

    config = {
        "project": {
            "seed": 42,
        },
        "data": {
            "csv_path": str(csv_path),
            "validation_split": 0.2,
            "normalize": True,
        },
        "training": {
            "batch_size": 4,
            "shuffle_buffer": 100,
            "seed": 42,
            "deterministic": True,
        },
        "augmentation": {
            "enabled": False,
        },
        "pipeline": {
            "cache_mode": "off",
            "prefetch": False,
        },
    }

    datasets, summary = build_datasets(config)

    assert set(datasets) == {
        "train",
        "validation",
        "public_test",
        "private_test",
    }

    assert sum(summary["train"].values()) == 28
    assert sum(summary["validation"].values()) == 7
    assert sum(summary["public_test"].values()) == 7
    assert sum(summary["private_test"].values()) == 7

    images, labels = next(iter(datasets["train"]))

    assert images.shape[1:] == (48, 48, 1)
    assert labels.ndim == 1
    assert images.dtype == tf.float32


def test_load_csv_rejects_fractional_emotion_labels(tmp_path):
    csv_path = tmp_path / "invalid.csv"

    pd.DataFrame(
        {
            "emotion": [1.5],
            "pixels": [make_pixel_string()],
            "Usage": ["Training"],
        }
    ).to_csv(csv_path, index=False)

    with pytest.raises(ValueError):
        load_fer2013_csv(csv_path)
