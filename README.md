# FER-2013 Facial Emotion Recognition

A deep learning project focused on building, customizing, and evaluating convolutional neural networks for facial emotion recognition using the FER-2013 dataset.

The project explores custom neural network components, activation functions, attention mechanisms, loss functions, transfer learning, and evaluation metrics to investigate their impact on facial emotion classification.

The primary objective is to develop and evaluate multiple deep learning model configurations while maintaining a reproducible training, evaluation, and benchmarking pipeline.

## Project Overview

Facial emotion recognition is a computer vision task that attempts to classify emotional expressions from facial images.

This project uses the FER-2013 dataset, which contains 48 × 48 grayscale facial images across seven emotion categories.

The implementation includes:

- Baseline and customized CNN architectures.
- Custom TensorFlow/Keras activation functions and layers.
- Residual connections and Squeeze-and-Excitation attention.
- Custom loss functions and evaluation metrics.
- Transfer learning using MobileNetV2.
- Controlled training and validation pipelines.
- Activation, loss, and architecture ablation experiments.
- PublicTest evaluation and class-level error analysis.
- GPU inference benchmarking.

The selected model is CustomNet Swish, which achieved 61.55% PublicTest accuracy and 54.31% Macro-F1.

**Final project report:** [report.md](report.md)

## Emotion Categories

| Label | Emotion |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Sad |
| 5 | Surprise |
| 6 | Neutral |

## Dataset

### FER-2013

FER-2013 provides three official partitions. The official Training partition is divided into training and validation subsets using stratified sampling.

| Partition | Images | Use |
|---|---:|---|
| Training subset | 25,838 | Model training |
| Validation subset | 2,871 | Model selection and early stopping |
| Official PublicTest | 3,589 | Experimental evaluation |
| Official PrivateTest | 3,589 | Held out and not evaluated |

The validation subset is created exclusively from the original Training partition using a stratified 90/10 split with random seed 42.

The official PrivateTest partition was not used for training, hyperparameter tuning, model selection, or reported evaluation.

PublicTest results are used for the experimental comparisons documented in this repository.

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
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── .vscode/
│   └── launch.json
│
├── configs/
│   └── default.yaml
│
├── data/
│   └── raw/
│       └── fer2013/
│
├── outputs/
│   └── evaluation/
│       └── model_benchmarks.csv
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
│   │   ├── metrics.py
│   │   └── transfer.py
│   │
│   ├── utils/
│   │   └── seed.py
│   │
│   ├── config.py
│   ├── evaluate.py
│   ├── inspect_data.py
│   ├── train.py
│   └── train_transfer.py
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
├── README.md
└── report.md
```

Generated checkpoints, TensorBoard logs, training histories, and cached datasets are stored separately from source code and are excluded from version control where configured.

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

### Baseline CNN

Implemented in `src/models/architectures.py`.

A conventional convolutional neural network used as a reference architecture.

Features include:

- Three convolutional stages.
- Batch normalization.
- ReLU activations.
- Max pooling.
- Dropout regularization.
- Global average pooling.
- Dense classification head.

### Custom CNN

A configurable architecture designed to evaluate the effects of custom components.

Features include:

- Configurable activation functions.
- Optional learnable Swish beta.
- Optional ResidualConv blocks.
- Optional SqueezeExcite2D channel attention.
- Configurable dropout.
- Seven-class classification output.

The custom architecture supports comparisons between configurations with and without residual and attention components.

### MobileNetV2 Transfer Learning

Implemented in `src/models/transfer.py` and `src/train_transfer.py`.

The transfer learning experiment uses MobileNetV2 with ImageNet pretrained weights.

The architecture:

- Accepts the original 48 × 48 grayscale images.
- Converts grayscale input into three channels.
- Resizes images to 224 × 224.
- Applies MobileNetV2 input normalization.
- Uses a pretrained MobileNetV2 backbone.
- Adds global average pooling, dropout, and a seven-class classification head.

The experiment includes two training stages:

1. Frozen backbone training.
2. Fine-tuning with selected backbone layers unfrozen while BatchNormalization layers remain frozen.

The selected transfer learning model is chosen using validation Macro-F1.

## Training Pipeline

Implemented in `src/train.py`.

The CNN training pipeline supports:

- Baseline and custom CNN architectures.
- Cross-entropy, label smoothing, and focal loss.
- ReLU, Swish, and HardSwish activations.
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

The best checkpoint is selected using validation Macro-F1.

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
python -m src.train --model custom --epochs 30 --activation swish --loss cross_entropy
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

### Train the Transfer Learning Model

```bash
python -m src.train_transfer --epochs-frozen 5 --epochs-finetune 5
```

The transfer learning script supports configurable frozen and fine-tuning epochs, fine-tuning depth, learning rates, patience, and pretrained weight selection.

### Evaluate a Saved Model

The evaluation module supports loading a saved model and generating classification metrics and evaluation artifacts.

```bash
python -m src.evaluate --help
```

### Additional Training Options

| Argument | Purpose |
|---|---|
| `--learning-rate` | Configure the optimizer learning rate |
| `--learnable-beta` | Enable learnable Swish beta |
| `--no-augmentation` | Disable training augmentation |
| `--patience` | Configure early stopping patience |

Use the following command to view all available CNN training options:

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

The latest verified local test run completed with **67 passed tests**. Warnings were reported separately and did not represent test failures.

A GitHub Actions workflow is configured to run the automated test suite on pushes and pull requests.

## Experimental Evaluation

Experiments use a fixed random seed of 42, batch size of 64, and a maximum of 12 epochs for the completed CNN comparisons. Early stopping uses a patience of four epochs.

The transfer learning experiment uses five frozen-stage epochs followed by five fine-tuning epochs.

Model selection uses validation Macro-F1. Reported classification results are from the official PublicTest partition.

### Experimental Results

| Model | Accuracy | Macro-F1 | Loss | Top-5 Accuracy |
|---|---:|---:|---:|---:|
| Baseline CNN, augmentation | 53.83% | 43.02% | 1.2166 | 96.77% |
| Baseline CNN, no augmentation | 58.04% | 49.46% | 1.1385 | 98.27% |
| CustomNet Swish | **61.55%** | **54.31%** | **1.0396** | **98.55%** |
| MobileNetV2, fine-tuned | 54.30% | 46.09% | 1.2248 | 97.46% |

CustomNet Swish achieved the strongest classification results among the completed experiments.

Compared with the unaugmented baseline, it improved accuracy by 3.51 percentage points and Macro-F1 by 4.85 percentage points.

### Activation Function Ablation

| Activation | Accuracy | Macro-F1 | Loss | Top-5 Accuracy |
|---|---:|---:|---:|---:|
| ReLU | 57.90% | 52.00% | 1.1053 | 98.11% |
| Swish | **61.55%** | **54.31%** | **1.0396** | **98.55%** |
| HardSwish | 58.71% | 52.67% | 1.1067 | 97.88% |

Swish achieved the strongest result in this comparison, improving accuracy by 3.65 percentage points and Macro-F1 by 2.31 percentage points over ReLU.

### Loss Function Ablation

| Loss Function | Accuracy | Macro-F1 | Loss | Top-5 Accuracy |
|---|---:|---:|---:|---:|
| Cross-entropy | **61.55%** | **54.31%** | 1.0396 | 98.55% |
| Label smoothing | 61.44% | 53.96% | 1.2297 | 98.24% |
| Focal loss | 59.43% | 51.94% | 0.6263 | 98.50% |

Cross-entropy achieved the highest accuracy and Macro-F1. Label smoothing produced a similar result but did not improve the measured classification metrics.

Loss values from different loss formulations are not directly comparable because each formulation calculates its objective differently. Accuracy and Macro-F1 provide more appropriate comparisons.

### Architectural Ablation

| Configuration | Parameters | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Residual + SE | 502,552 | **61.55%** | **54.31%** |
| Residual, no SE | 499,626 | 59.99% | 51.79% |
| No residual, SE | 308,117 | 59.13% | 52.46% |
| Neither component | 305,191 | 58.79% | 50.94% |

The complete architecture achieved the strongest result.

Removing SE while retaining residual connections reduced Macro-F1 by 2.52 percentage points. Removing residual connections while retaining SE reduced Macro-F1 by 1.85 percentage points. Removing both components reduced Macro-F1 by 3.37 percentage points.

These results suggest that both architectural components contributed to performance in the tested configuration.

### Transfer Learning Results

MobileNetV2 was evaluated using a frozen backbone stage followed by fine-tuning.

| Stage | Best Validation Macro-F1 |
|---|---:|
| Frozen backbone | 38.64% |
| Fine-tuned backbone | **45.97%** |

The fine-tuned stage improved validation Macro-F1 by approximately 7.33 percentage points over the frozen stage.

The selected fine-tuned model achieved the following PublicTest results:

| Metric | Result |
|---|---:|
| Accuracy | 54.30% |
| Macro-F1 | 46.09% |
| Loss | 1.2248 |
| Top-5 Accuracy | 97.46% |

MobileNetV2 demonstrated that fine-tuning improved transfer learning performance, although the resulting model did not outperform CustomNet Swish in these experiments.

## Error Analysis

The selected CustomNet Swish model achieved 61.55% overall PublicTest accuracy and 54.31% Macro-F1.

Class-level F1 results show uneven performance across emotion categories.

| Emotion | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Angry | 0.49 | 0.62 | 0.55 | 467 |
| Disgust | 0.62 | 0.14 | 0.23 | 56 |
| Fear | 0.49 | 0.28 | 0.36 | 496 |
| Happy | 0.83 | 0.85 | 0.84 | 895 |
| Sad | 0.49 | 0.56 | 0.52 | 653 |
| Surprise | 0.81 | 0.69 | 0.75 | 415 |
| Neutral | 0.53 | 0.59 | 0.56 | 607 |

Happy was classified most successfully, with an F1-score of 0.84. Surprise also performed relatively well, with an F1-score of 0.75.

Fear was more difficult to classify, with an F1-score of 0.36. Disgust was the weakest category, with an F1-score of 0.23 and recall of 0.14.

The relatively small disgust class, which contained only 56 PublicTest examples, may contribute to this result.

These findings indicate that class imbalance and visual similarities between expressions remain important challenges. Future work should investigate targeted improvements for underrepresented classes and more carefully calibrated augmentation.

## Model Size and Inference Benchmarking

Inference benchmarks were collected using TensorFlow 2.21.0 on a GPU-enabled environment.

| Model | Parameters | Model Size | Batch 1 Latency | Batch 64 Latency/Image |
|---|---:|---:|---:|---:|
| Baseline CNN | 305,191 | 3.60 MB | 1.926 ms | 0.073 ms |
| CustomNet Swish | 502,552 | 5.95 MB | 2.426 ms | 0.157 ms |
| MobileNetV2 Frozen | 2,266,951 | 9.29 MB | 5.252 ms | 1.272 ms |
| MobileNetV2 Fine-tuned | 2,266,951 | 9.21 MB | 5.374 ms | 1.270 ms |

The baseline CNN provided the fastest inference and smallest model size.

CustomNet Swish required approximately 26% more single-image inference time than the baseline while delivering substantially better classification performance.

MobileNetV2 had the largest parameter count and highest inference latency. Fine-tuning did not materially change inference speed compared with the frozen version.

These measurements reflect the tested GPU environment and should not be interpreted as CPU or mobile-device performance.

The complete benchmark results are available in:

`outputs/evaluation/model_benchmarks.csv`

## Interpretation and Limitations

The experiments favor CustomNet Swish with residual connections, SE attention, and cross-entropy loss.

The augmented baseline performed below the unaugmented baseline in the observed runs. This should not be interpreted as evidence that augmentation is inherently harmful. The results are individual experimental runs and may be influenced by augmentation settings and training variation.

The experiments were not repeated across multiple random seeds. Consequently, the observed differences are exploratory and should not be interpreted as statistically significant.

PublicTest was evaluated across multiple experimental configurations to compare model performance. Although it was excluded from training and validation-based checkpoint selection, repeated evaluation means it should be interpreted as a comparative evaluation partition rather than an untouched final holdout.

The official PrivateTest partition was not evaluated.

## Artifacts and Outputs

Evaluation artifacts are stored in the repository under:

```text
outputs/
└── evaluation/
    └── model_benchmarks.csv
```

Training checkpoints, experiment histories, and TensorBoard logs were persisted in Google Drive during Colab experiments.

The experiment artifact directory is:

```text
FER2013/
└── experiment_artifacts/
    ├── checkpoints/
    ├── history/
    └── evaluation/
```

The selected CustomNet Swish experiment was:

```text
custom_cross_entropy_swish_fixed-beta_residual_se_aug_epochs12_lr0.001_batch64_seed42_patience4_20261213_163950_684221
```

Its best checkpoint was:

```text
custom_cross_entropy_swish_fixed-beta_residual_se_aug_epochs12_lr0.001_batch64_seed42_patience4_20261213_163950_684221_best.keras
```

The checkpoint was successfully restored and evaluated on PublicTest.

Generated datasets, checkpoints, training histories, and TensorBoard logs are not required to be committed to the source repository. Their preservation and availability should be verified separately when reproducing the experiments.

## Final Project Report

The complete project report provides a concise overview of the methodology, experimental results, ablations, inference benchmarks, error analysis, and recommendations.

[Read the Final Project Report](report.md)

The cleaned, submission-ready experiment notebook is available at:

[Open the Submission Notebook](notebooks/FER2013_Final_Experiments_Submission.ipynb)

## Reproducibility

Reproducibility is an important part of this project.

Random seeds and controlled data processing are used to support consistent experimental results.

The implementation includes:

- Centralized configuration in `configs/default.yaml`.
- Controlled random seeds.
- Deterministic execution options.
- Stratified validation sampling.
- Consistent preprocessing.
- Documented training parameters.
- Automated component and pipeline tests.
- GitHub Actions test automation.

## Current Development and Submission Status

### Completed

- [x] Repository initialization and project configuration.
- [x] FER-2013 dataset loading and validation.
- [x] Image preprocessing and normalization.
- [x] Stratified training and validation split.
- [x] Separate official PublicTest and PrivateTest partitions.
- [x] Training data augmentation.
- [x] TensorFlow data pipeline.
- [x] Random seed utilities.
- [x] Dataset inspection module.
- [x] Dataset exclusion from Git.
- [x] Custom Swish activation.
- [x] Custom HardSwish activation.
- [x] ResidualConv layer.
- [x] SqueezeExcite2D layer.
- [x] Label smoothing cross-entropy.
- [x] Multiclass focal loss.
- [x] Macro-F1 metric.
- [x] Top-K accuracy metric.
- [x] Baseline CNN architecture.
- [x] Custom CNN architecture.
- [x] MobileNetV2 transfer learning implementation.
- [x] Frozen and fine-tuned transfer learning stages.
- [x] Training and evaluation pipelines.
- [x] Model checkpointing and logging.
- [x] Baseline CNN experiments with and without augmentation.
- [x] Activation-function ablation experiments.
- [x] Loss-function ablation experiments.
- [x] Residual and SE architectural ablation experiments.
- [x] Best custom model selection using validation Macro-F1.
- [x] PublicTest evaluation of selected models.
- [x] Class-level error analysis.
- [x] GPU inference benchmarking.
- [x] Benchmark CSV copied into the repository.
- [x] Final project report.
- [x] VS Code launch configurations.
- [x] GitHub Actions test workflow.
- [x] Local automated test suite: 67 passed, 0 failed.

### Final Submission Checklist

- [ ] Verify all required files are included in the repository.
- [ ] Verify the repository is publicly accessible.
- [ ] Record the final grading commit hash in this README.
- [ ] Create the `v1.0-submission` Git tag and release.
- [ ] Verify the final repository URL and submission access.

The project has completed its model implementation, experimental comparisons, transfer learning evaluation, benchmarking, and report preparation. Remaining submission tasks concern repository verification and final release preparation.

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

## Grading commit

`7eca7256d1c85c2d2c18df052178ed7ae4721861`

