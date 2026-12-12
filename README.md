# FER-2013 Facial Emotion Recognition

A deep learning project focused on building, customizing, and evaluating convolutional neural networks for facial emotion recognition using the FER-2013 dataset.

The project explores custom neural network components, activation functions, attention mechanisms, loss functions, and evaluation metrics to investigate their impact on facial emotion classification.

The primary objective is to develop and evaluate multiple deep learning model configurations while maintaining a reproducible training and evaluation pipeline.

The project also investigates how architectural changes and custom components influence classification performance, computational efficiency, and model size.

## Project Overview

Facial emotion recognition is a computer vision task that attempts to classify emotional expressions from facial images.

This project uses the FER-2013 dataset, which contains 48 × 48 grayscale facial images across seven emotion categories.

The current implementation includes custom TensorFlow/Keras components, baseline and custom CNN architectures, and a training pipeline. Experimental comparisons and final performance conclusions remain in progress.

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
| PublicTest | Evaluation during model development |
| PrivateTest | Additional held-out evaluation |

The validation subset is created exclusively from the original Training partition using stratified sampling.

The official PublicTest and PrivateTest partitions are preserved and excluded from training and validation to prevent data leakage.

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

The dataset itself is excluded from Git because of its size. Dataset documentation and citation information should be retained with the dataset.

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
│   │   ├── __init__.py
│   │   ├── activations.py
│   │   ├── architectures.py
│   │   ├── layers.py
│   │   ├── losses.py
│   │   └── metrics.py
│   │
│   ├── utils/
│   │   └── seed.py
│   │
│   ├── config.py
│   ├── inspect_data.py
│   └── train.py
│
├── tests/
│   ├── data/
│   │   └── test_fer2013.py
│   │
│   └── models/
│       ├── test_activations.py
│       ├── test_layers.py
│       ├── test_losses.py
│       └── test_metrics.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

Generated checkpoints, TensorBoard logs, CSV training logs, and cached datasets are stored separately from source code and are excluded from version control where configured.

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

Implemented functionality includes:

- Loading and validating FER-2013 CSV data.
- Validating emotion labels and image pixel values.
- Converting image data into 48 × 48 grayscale tensors.
- Normalizing pixel values to the range [0, 1].
- Preserving the official dataset partitions.
- Creating a stratified validation split from Training.
- Applying data augmentation exclusively to training data.
- Building TensorFlow data pipelines with batching, caching, and prefetching.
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

## Custom Loss Functions

Implemented in `src/models/losses.py`.

**LabelSmoothingCrossEntropy**

Implements multiclass cross-entropy with label smoothing.

Features include:

- Configurable smoothing parameter.
- Sparse integer class labels.
- Logit-based loss calculation.
- Keras serialization support.

**FocalLossMulticlass**

Implements multiclass focal loss to adjust the contribution of individual training examples.

Features include:

- Configurable focusing parameter gamma.
- Optional scalar or per-class alpha weighting.
- Logit-based loss calculation.
- Numerically stable probability calculations.
- Keras serialization support.

## Custom Evaluation Metrics

Implemented in `src/models/metrics.py`.

**MacroF1**

A streaming macro-averaged F1 metric based on a multiclass confusion matrix. The metric calculates F1 independently for each class and averages across the configured classes.

**TopKAccuracy**

Measures whether the correct class appears among the model's top K predictions.

The training pipeline tracks:

- Top-1 accuracy.
- Top-5 accuracy.

## Model Architectures

Implemented in `src/models/architectures.py`.

**Baseline CNN**

A conventional convolutional neural network used as a reference architecture.

Features include:

- Three convolutional stages.
- Batch normalization.
- ReLU activations.
- Max pooling.
- Dropout regularization.
- Global average pooling.
- Dense classification head.

**Custom CNN**

A configurable architecture designed to evaluate the effects of custom components.

Features include:

- Configurable activation functions.
- Optional learnable Swish beta.
- Optional ResidualConv blocks.
- Optional SqueezeExcite2D channel attention.
- Configurable dropout.
- Seven-class classification output.

The custom architecture supports comparisons between configurations with and without residual and attention components.

## Training Pipeline

Implemented in `src/train.py`.

The training pipeline supports:

- Baseline and custom CNN architectures.
- Cross-entropy, label smoothing, and focal loss.
- ReLU, Swish, and HardSwish activations for the custom architecture.
- Optional learnable Swish beta.
- Optional residual connections.
- Optional Squeeze-and-Excitation attention.
- Configurable training epochs and learning rate.
- Training augmentation control.
- Early stopping.
- Learning-rate reduction on plateau.
- Model checkpointing.
- CSV training logs.
- TensorBoard logging.
- NaN termination.
- PublicTest evaluation.

The best checkpoint is selected using validation Macro F1.

Both the best and final trained models are saved in Keras format.

### Train the Baseline Model

```bash
python -m src.train --model baseline --epochs 30
```

Run a short smoke test without augmentation:

```bash
python -m src.train --model baseline --epochs 1 --no-augmentation
```

### Train the Custom Model

```bash
python -m src.train --model custom --epochs 30 --activation swish --loss label_smoothing
```

### Experiment with Activation Functions

```bash
python -m src.train --model custom --epochs 30 --activation relu
```

```bash
python -m src.train --model custom --epochs 30 --activation swish
```

```bash
python -m src.train --model custom --epochs 30 --activation hard_swish
```

### Experiment with Loss Functions

```bash
python -m src.train --model custom --epochs 30 --loss cross_entropy
```

```bash
python -m src.train --model custom --epochs 30 --loss label_smoothing
```

```bash
python -m src.train --model custom --epochs 30 --loss focal
```

### Experiment with Residual and Attention Components

Disable residual connections:

```bash
python -m src.train --model custom --epochs 30 --no-residual
```

Disable Squeeze-and-Excitation attention:

```bash
python -m src.train --model custom --epochs 30 --no-se
```

### Additional Training Options

| Argument | Purpose |
|---|---|
| `--learning-rate` | Configure the optimizer learning rate |
| `--learnable-beta` | Enable learnable Swish beta |
| `--no-augmentation` | Disable training augmentation |
| `--patience` | Configure early stopping patience |

Use the following command to view all available command-line options:

```bash
python -m src.train --help
```

## Testing and Code Quality

Custom components are tested independently before integration into model architectures.

Testing covers:

- Forward-pass behavior.
- Output shape preservation.
- Numerical stability.
- Gradient propagation.
- Trainable parameters.
- Serialization and configuration reconstruction.
- Weight restoration.

Run the complete automated test suite:

```bash
python -m pytest -q
```

Run the model component tests:

```bash
python -m pytest tests/models -q
```

Run the data pipeline tests:

```bash
python -m pytest tests/data -q
```

Run Ruff checks:

```bash
ruff check .
```

The latest reported local validation completed with passing tests and Ruff checks. Warnings were reported separately and should not be interpreted as test failures.

## Experimental Evaluation

Model performance will be assessed using multiple measures rather than classification accuracy alone.

### Controlled Ablation Experiments

Three controlled experiments investigate the effects of individual design choices:

| Experiment | Comparison | Implementation status |
|---|---|---|
| Activation functions | ReLU vs. Swish vs. HardSwish | Components and training options implemented; experiments pending |
| Loss functions | Cross-entropy vs. label smoothing vs. focal loss | Implemented; experiments pending |
| Architectural components | With vs. without ResidualConv and SqueezeExcite2D | Implemented; experiments pending |

### Evaluation Criteria

Planned evaluation criteria include:

- Classification accuracy.
- Macro F1 score.
- Top-K accuracy.
- Per-class classification performance.
- Inference latency.
- Model size.
- Error analysis and confusion matrices.

The final evaluation will compare model configurations and examine the effects of the controlled ablation experiments.

A transfer learning architecture is also part of the broader project plan but has not yet been implemented in the current training pipeline.

The best-performing model will be exported for future inference and demonstration after the experiments are completed.

No experimental performance improvements should be claimed until the corresponding experiments have been completed and evaluated.

## Artifacts and Outputs

Training artifacts are generated locally.

Expected output locations include:

| Artifact | Location |
|---|---|
| Best model checkpoint | `checkpoints/` |
| Final model checkpoint | `checkpoints/` |
| TensorBoard logs | `logs/` |
| Cached datasets | `outputs/cache/` |

Generated artifacts and datasets are not required to be committed to the repository.

## Reproducibility

Reproducibility is an important part of this project.

Random seeds and controlled data processing are used to support consistent experimental results.

Model configurations and experimental settings should be documented so that results can be reproduced and compared.

The implementation includes:

- Centralized configuration in `configs/default.yaml`.
- Controlled random seeds.
- Deterministic execution options.
- Stratified validation sampling.
- Consistent preprocessing.
- Documented training parameters.
- Automated component and pipeline tests.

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
- [x] Dataset exclusion from Git.
- [x] Custom Swish activation.
- [x] Custom HardSwish activation.
- [x] ResidualConv layer.
- [x] SqueezeExcite2D layer.
- [x] Custom activation and layer unit tests.
- [x] Model component serialization tests.
- [x] Label smoothing cross-entropy.
- [x] Multiclass focal loss.
- [x] Macro F1 metric.
- [x] Top-K accuracy metric.
- [x] Baseline CNN architecture.
- [x] Custom CNN architecture.
- [x] Training and evaluation pipeline.
- [x] Model checkpointing and logging.
- [x] Automated tests for implemented functionality.
- [x] Ruff validation.
- [x] One-epoch baseline smoke test completed successfully.

### Remaining Work

- [ ] Complete full-duration model training.
- [ ] Run controlled activation-function experiments.
- [ ] Run controlled loss-function experiments.
- [ ] Run residual and attention ablations.
- [ ] Implement and evaluate a transfer learning architecture.
- [ ] Compare model accuracy and Macro F1.
- [ ] Benchmark inference latency and model size.
- [ ] Perform per-class error analysis.
- [ ] Generate final evaluation visualizations.
- [ ] Export the selected best-performing model.
- [ ] Complete the final project report.
- [ ] Prepare the final submission release.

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
**Status:** Core implementation complete; experimental evaluation in progress
