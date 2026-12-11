# FER-2013 Facial Emotion Recognition

A deep learning project focused on building, customizing, and evaluating convolutional neural networks for facial emotion recognition using the FER-2013 dataset.

The project explores custom neural network components, activation functions, attention mechanisms, loss functions, and evaluation metrics to investigate their impact on facial emotion classification.

## Project Overview

Facial emotion recognition is a computer vision task that attempts to classify emotional expressions from facial images.

This project uses the FER-2013 dataset, which contains 48 × 48 grayscale facial images across seven emotion categories.

The primary objective is to develop and evaluate multiple deep learning model configurations while maintaining a reproducible training and evaluation pipeline.

The project also investigates how architectural changes and custom components influence classification performance, computational efficiency, and model size.

## Emotion Categories

| Label | Emotion |
|---|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Sad |
| 5 | Surprise |
| 6 | Neutral |

## Dataset

### FER-2013

The dataset is organized into three official partitions:

| Partition | Purpose |
|---|---|
| Training | Model training and training data validation split |
| PublicTest | Final evaluation |
| PrivateTest | Additional final evaluation |

The validation subset is created exclusively from the original Training partition using stratified sampling.

The official PublicTest and PrivateTest partitions are preserved and excluded from training and model tuning to prevent data leakage.

### Dataset Location

Place the extracted dataset files in the following directory:

```text
data/
└── raw/
    └── fer2013/
        ├── fer2013.csv
        ├── fer2013.bib
        └── README
```

The dataset itself is excluded from Git because of its size. Dataset documentation and citation information are included in the repository.

## Project Structure

```text
fer2013-tf-customization-final/
│
├── configs/
│   └── default.yaml
│
├── data/
│   └── raw/
│       └── fer2013/
│
├── src/
│   ├── data/
│   │   └── fer2013.py
│   │
│   ├── models/
│   │   ├── activations.py
│   │   └── layers.py
│   │
│   ├── utils/
│   │   └── seed.py
│   │
│   ├── config.py
│   └── inspect_data.py
│
├── tests/
│   ├── data/
│   │   └── test_fer2013.py
│   │
│   └── models/
│       ├── test_activations.py
│       └── test_layers.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

Additional modules and directories will be introduced as model development and experimentation progress.

## Technologies

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- Pytest
- Ruff
- Git and GitHub

## Environment Setup

Clone the repository:

```bash
git clone https://github.com/Arnoldlarry15/fer2013-tf-customization-final.git
cd fer2013-tf-customization-final
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Data Pipeline

The data processing pipeline is designed to provide consistent and reproducible input for model training and evaluation.

Current functionality includes:

- Loading and validating FER-2013 CSV data.
- Validating emotion labels and image pixel values.
- Converting image data into 48 × 48 grayscale tensors.
- Normalizing pixel values to the range [0, 1].
- Preserving the official dataset partitions.
- Creating a stratified validation split from Training.
- Applying data augmentation exclusively to training data.
- Building TensorFlow data pipelines with batching and prefetching.
- Supporting reproducibility through controlled random seeds.

### Inspect the Dataset

Run the data inspection module:

```bash
python -m src.inspect_data
```

## Custom Model Components

The project includes independently implemented TensorFlow/Keras components designed to support controlled architectural experimentation.

### Custom Activation Functions

Implemented in `src/models/activations.py`.

**Swish**

Implements the Swish activation function:

\[
f(x)=x\cdot\sigma(\beta x)
\]

Features include:

- Optional learnable beta parameter.
- Exponential parameterization of learnable beta to maintain positivity.
- Keras serialization support.

**HardSwish**

Implements a computationally efficient approximation of Swish.

Features include:

- Custom gradient implementation.
- TensorFlow-compatible gradient propagation.
- Keras serialization support.

### Custom Neural Network Layers

Implemented in `src/models/layers.py`.

**ResidualConv**

A channel-preserving residual convolution block:

\[
y=x+\alpha\cdot F(x)
\]

The residual branch incorporates convolution, activation, batch normalization, and dropout.

Features include:

- Learnable residual scaling parameter.
- Exponential parameterization of the scaling factor.
- Residual connections.
- Configurable activation and dropout.
- Keras serialization support.

**SqueezeExcite2D**

A channel-attention mechanism that learns the relative importance of feature channels.

The layer uses global average pooling, channel reduction, nonlinear activation, channel expansion, and sigmoid gating.

Features include:

- Adaptive channel recalibration.
- Configurable reduction ratio.
- Channel-wise feature scaling.
- Keras serialization support.

### Component Testing

Custom components are tested independently before integration into model architectures.

Testing covers:

- Forward-pass behavior.
- Output shape preservation.
- Numerical stability.
- Gradient propagation.
- Trainable parameters.
- Serialization and configuration reconstruction.
- Weight restoration.

The current custom activation and layer test suite has **28 passing tests**, as reported during development.

## Testing and Code Quality

Run the complete automated test suite:

```bash
python -m pytest -q
```

Run the model component tests:

```bash
python -m pytest tests/models -q
```

Run Ruff checks:

```bash
python -m ruff check src tests
```

The current model component tests have passed, and Ruff checks have passed during development.

Additional tests will be introduced as custom loss functions, evaluation metrics, and training functionality are implemented.

## Model Development Plan

The project will explore four model variants and three controlled ablation experiments.

Planned model development includes:

- Baseline convolutional neural network.
- Augmented convolutional neural network.
- Transfer learning architecture.
- Custom architecture incorporating the implemented components.

Additional custom components planned for implementation:

- Label smoothing cross-entropy.
- Multiclass focal loss.
- Macro F1 metric.
- Top-K accuracy metric.

Each component will be tested independently before integration into the model architectures.

### Controlled Ablation Experiments

Three controlled experiments will investigate the effects of individual design choices:

1. **Activation functions:** ReLU versus Swish versus HardSwish.
2. **Loss functions:** Standard cross-entropy versus label smoothing versus focal loss.
3. **Architectural components:** With versus without ResidualConv and SqueezeExcite2D.

## Evaluation Strategy

Model performance will be assessed using multiple measures rather than classification accuracy alone.

Planned evaluation criteria include:

- Classification accuracy.
- Macro F1 score.
- Top-K accuracy.
- Per-class classification performance.
- Inference latency.
- Model size.
- Error analysis and confusion matrices.

The final evaluation will compare the four model variants and examine the effects of the controlled ablation experiments.

The best-performing model will be exported for future inference and demonstration.

## Reproducibility

Reproducibility is an important part of this project.

Random seeds and controlled data processing are used to support consistent experimental results.

Model configurations and experimental settings will be documented so that results can be reproduced and compared.

## Current Development Status

### Completed

- [x] Repository initialization and initial commit.
- [x] Project configuration.
- [x] FER-2013 dataset loading and validation.
- [x] Image preprocessing and normalization.
- [x] Stratified training and validation split.
- [x] Training data augmentation.
- [x] TensorFlow data pipeline.
- [x] Random seed utilities.
- [x] Dataset inspection module.
- [x] Initial automated data pipeline tests.
- [x] Dataset exclusion from Git.
- [x] Custom Swish activation.
- [x] Custom HardSwish activation.
- [x] ResidualConv layer.
- [x] SqueezeExcite2D layer.
- [x] Custom activation and layer unit tests.
- [x] Model component serialization tests.
- [x] Ruff validation for implemented components.

### Remaining Work

- [ ] Label smoothing cross-entropy.
- [ ] Multiclass focal loss.
- [ ] Macro F1 metric.
- [ ] Top-K accuracy metric.
- [ ] Four model architectures.
- [ ] Three controlled ablation experiments.
- [ ] Model training and evaluation.
- [ ] Performance comparison and error analysis.
- [ ] Best model export.
- [ ] Continuous integration with GitHub Actions.
- [ ] Final project report.

## Project Goals

The broader goal is to understand how custom architectural components and training strategies affect deep learning performance in facial emotion recognition.

Beyond achieving strong classification performance, this project emphasizes reproducibility, controlled experimentation, software quality, and transparent evaluation.

## License and Dataset Attribution

The FER-2013 dataset is distributed separately from this repository.

Please refer to the included dataset documentation and bibliographic citation for information about the original dataset.

The licensing and usage terms of the dataset and its original publication should be respected independently of this project's repository license.

---

**Project:** FER-2013 Facial Emotion Recognition
**Framework:** TensorFlow / Keras
**Language:** Python
**Status:** Active Development
