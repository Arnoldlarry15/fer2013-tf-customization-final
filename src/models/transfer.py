"""MobileNetV2 transfer-learning architecture for FER-2013."""

import tensorflow as tf


def build_transfer_model(
    input_shape=(48, 48, 1),
    num_classes=7,
    weights="imagenet",
    dropout_rate=0.30,
    name="fer2013_mobilenetv2",
):
    """
    Build a MobileNetV2 classifier for grayscale FER-2013 images.

    Input images are expected to be normalized to [0, 1].
    The model converts grayscale to RGB, resizes to 224x224,
    and scales pixels to [-1, 1] for MobileNetV2.

    The pretrained backbone is frozen initially. Call
    configure_fine_tuning() before the fine-tuning stage.
    """
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must be in the range [0, 1).")

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    inputs = tf.keras.Input(
        shape=input_shape,
        name="grayscale_image",
    )

    # Convert one grayscale channel into three identical RGB channels.
    x = tf.keras.layers.Concatenate(
        axis=-1,
        name="grayscale_to_rgb",
    )([inputs, inputs, inputs])

    # MobileNetV2 expects 224x224 RGB images.
    x = tf.keras.layers.Resizing(
        224,
        224,
        name="resize_for_mobilenet",
    )(x)

    # Equivalent to MobileNetV2 preprocess_input for [0, 1] pixels:
    # (pixel * 255 / 127.5) - 1 = (pixel * 2) - 1.
    x = tf.keras.layers.Rescaling(
        scale=2.0,
        offset=-1.0,
        name="mobilenet_normalization",
    )(x)

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=weights,
    )

    backbone.trainable = False

    # Keep BatchNormalization in inference mode, including during
    # fine-tuning, to avoid destabilizing pretrained statistics.
    features = backbone(
        x,
        training=False,
    )

    x = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling",
    )(features)

    x = tf.keras.layers.Dropout(
        dropout_rate,
        name="classifier_dropout",
    )(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        name="logits",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=name,
    )

    return model, backbone


def configure_fine_tuning(backbone, trainable_layers=30):
    """
    Unfreeze the final backbone layers for fine-tuning.

    BatchNormalization layers remain frozen to preserve
    pretrained moving statistics.
    """
    if trainable_layers < 1:
        raise ValueError("trainable_layers must be at least 1.")

    backbone.trainable = True

    cutoff = max(
        0,
        len(backbone.layers) - trainable_layers,
    )

    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= cutoff

        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    return sum(
        1
        for layer in backbone.layers
        if layer.trainable
    )