from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src.config import PROJECT_ROOT
from src.utils.seed import set_global_seed

EMOTION_LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
]

EXPECTED_COLUMNS = {"emotion", "pixels", "Usage"}
VALID_PARTITIONS = {"Training", "PublicTest", "PrivateTest"}


def parse_pixel_string(pixel_string):
    """Convert a FER-2013 pixel string into a 48x48 grayscale image."""
    pixels = np.fromstring(
        str(pixel_string),
        sep=" ",
        dtype=np.float32,
    )

    if pixels.size != 48 * 48:
        raise ValueError(
            f"Expected 2304 pixels, received {pixels.size}."
        )

    if not np.all(np.isfinite(pixels)):
        raise ValueError("Pixel data contains non-finite values.")

    if np.any(pixels < 0) or np.any(pixels > 255):
        raise ValueError("Pixel values must be between 0 and 255.")

    return pixels.reshape(48, 48, 1)


def load_fer2013_csv(csv_path, normalize=True):
    """
    Load FER-2013 and preserve its official dataset partitions.

    Returns:
        Dictionary containing Training, PublicTest, and PrivateTest.
    """
    csv_path = Path(csv_path)

    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}"
        )

    dataframe = pd.read_csv(csv_path)

    missing = EXPECTED_COLUMNS - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    dataframe["Usage"] = (
        dataframe["Usage"].astype(str).str.strip()
    )

    unknown_partitions = (
        set(dataframe["Usage"].unique()) - VALID_PARTITIONS
    )

    if unknown_partitions:
        raise ValueError(
            f"Unexpected dataset partitions: {unknown_partitions}"
        )

        # Convert labels to numeric values without losing fractional information.
    emotion_values = pd.to_numeric(
        dataframe["emotion"],
        errors="raise",
    )

    # Validate that every label is finite.
    emotion_array = emotion_values.to_numpy(dtype=np.float64)

    if not np.isfinite(emotion_array).all():
        raise ValueError("Emotion labels must contain only finite numeric values.")

    # Reject fractional labels before integer conversion.
    if not np.equal(emotion_array, np.floor(emotion_array)).all():
        raise ValueError("Emotion labels must be integers from 0 to 6.")

    # Validate the permitted emotion-label range.
    if not np.isin(emotion_array, range(7)).all():
        raise ValueError("Emotion labels must be integers from 0 to 6.")

    # Convert to integers only after all validation succeeds.
    dataframe["emotion"] = emotion_array.astype(np.int64)

    images = np.stack(
        [
            parse_pixel_string(value)
            for value in dataframe["pixels"]
        ]
    )

    if normalize:
        images = images / 255.0

    images = images.astype(np.float32)

    labels = dataframe["emotion"].to_numpy(
        dtype=np.int64
    )

    usages = dataframe["Usage"].to_numpy()

    partitions = {}

    for partition in (
        "Training",
        "PublicTest",
        "PrivateTest",
    ):
        mask = usages == partition

        partitions[partition] = {
            "images": images[mask],
            "labels": labels[mask],
        }

    return partitions


def get_class_counts(labels):
    """Return the number of examples belonging to each emotion."""
    counts = np.bincount(
        labels,
        minlength=len(EMOTION_LABELS),
    )

    return {
        EMOTION_LABELS[index]: int(counts[index])
        for index in range(len(EMOTION_LABELS))
    }


def create_augmentation(config):
    """Build the training-only augmentation pipeline."""
    augmentation_config = config["augmentation"]

    layers = []

    if augmentation_config.get("horizontal_flip", True):
        layers.append(
            tf.keras.layers.RandomFlip("horizontal")
        )

    rotation = augmentation_config.get(
        "rotation_factor", 0.05
    )

    if rotation:
        layers.append(
            tf.keras.layers.RandomRotation(rotation)
        )

    zoom = augmentation_config.get(
        "zoom_factor", 0.10
    )

    if zoom:
        layers.append(
            tf.keras.layers.RandomZoom(
                height_factor=zoom,
                width_factor=zoom,
            )
        )

    contrast = augmentation_config.get(
        "contrast_factor", 0.10
    )

    if contrast:
        layers.append(
            tf.keras.layers.RandomContrast(contrast)
        )

    if not layers:
        return None

    return tf.keras.Sequential(
        layers,
        name="train_augmentation",
    )


def make_dataset(
    images,
    labels,
    config,
    name,
    training=False,
):
    """
    Build a TensorFlow dataset with caching, optional augmentation,
    batching, and prefetching.
    """
    pipeline_config = config["pipeline"]
    training_config = config["training"]

    dataset = tf.data.Dataset.from_tensor_slices(
        (images, labels)
    )

    # Cache before augmentation so randomized transformations
    # can be different across training epochs.
    cache_mode = pipeline_config.get(
        "cache_mode", "disk"
    )

    if cache_mode == "memory":
        dataset = dataset.cache()

    elif cache_mode == "disk":
        cache_dir = Path(
            pipeline_config["cache_dir"]
        )

        if not cache_dir.is_absolute():
            cache_dir = PROJECT_ROOT / cache_dir

        cache_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        dataset = dataset.cache(
            str(cache_dir / name)
        )

    elif cache_mode != "off":
        raise ValueError(
            f"Unknown cache mode: {cache_mode}"
        )

    if training:
        dataset = dataset.shuffle(
            buffer_size=min(
                len(images),
                training_config.get(
                    "shuffle_buffer", 8192
                ),
            ),
            seed=training_config.get("seed", 42),
            reshuffle_each_iteration=True,
        )

        if config["augmentation"].get(
            "enabled", True
        ):
            augmenter = create_augmentation(config)

            if augmenter is not None:

                def augment_image(image, label):
                    image = augmenter(
                        image,
                        training=True,
                    )

                    # Keep augmented pixel values normalized.
                    image = tf.clip_by_value(
                        image,
                        0.0,
                        1.0,
                    )

                    return image, label

                dataset = dataset.map(
                    augment_image,
                    num_parallel_calls=tf.data.AUTOTUNE,
                )

    dataset = dataset.batch(
        training_config.get("batch_size", 64)
    )

    if pipeline_config.get("prefetch", True):
        dataset = dataset.prefetch(
            tf.data.AUTOTUNE
        )

    options = tf.data.Options()

    options.deterministic = training_config.get(
        "deterministic", True
    )

    return dataset.with_options(options)


def build_datasets(config):
    """
    Load FER-2013, split training into train/validation,
    and create four independent TensorFlow datasets.
    """
    seed = config["project"].get("seed", 42)

    set_global_seed(
        seed,
        deterministic=config["training"].get(
            "deterministic", True
        ),
    )

    data_config = config["data"]

    partitions = load_fer2013_csv(
        data_config["csv_path"],
        normalize=data_config.get(
            "normalize", True
        ),
    )

    training_images = partitions["Training"]["images"]
    training_labels = partitions["Training"]["labels"]

    validation_fraction = data_config.get(
        "validation_split", 0.10
    )

    if not 0 < validation_fraction < 1:
        raise ValueError(
            "validation_split must be between 0 and 1."
        )

    (
        train_images,
        validation_images,
        train_labels,
        validation_labels,
    ) = train_test_split(
        training_images,
        training_labels,
        test_size=validation_fraction,
        random_state=seed,
        stratify=training_labels,
    )

    datasets = {
        "train": make_dataset(
            train_images,
            train_labels,
            config,
            name="train",
            training=True,
        ),

        "validation": make_dataset(
            validation_images,
            validation_labels,
            config,
            name="validation",
        ),

        "public_test": make_dataset(
            partitions["PublicTest"]["images"],
            partitions["PublicTest"]["labels"],
            config,
            name="public_test",
        ),

        "private_test": make_dataset(
            partitions["PrivateTest"]["images"],
            partitions["PrivateTest"]["labels"],
            config,
            name="private_test",
        ),
    }

    summary = {
        "train": get_class_counts(train_labels),

        "validation": get_class_counts(
            validation_labels
        ),

        "public_test": get_class_counts(
            partitions["PublicTest"]["labels"]
        ),

        "private_test": get_class_counts(
            partitions["PrivateTest"]["labels"]
        ),
    }

    return datasets, summary
