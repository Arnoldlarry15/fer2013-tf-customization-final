# FER-2013 Facial Emotion Classification: Model Customization and Evaluation

## 1. Objective and methodology

This project evaluates deep learning approaches for classifying facial expressions into seven emotion categories using the FER-2013 dataset. The experiments compare a baseline convolutional neural network (CNN), an augmented CNN, a transfer learning approach using MobileNetV2, and a customized CNN architecture incorporating Swish activation, residual connections, and squeeze-and-excitation (SE) blocks.

The dataset contains 35,887 images. The official Training partition contains 28,709 images, while PublicTest and PrivateTest each contain 3,589 images. The Training partition was divided into stratified training and validation subsets using random seed 42. Model selection was based on validation Macro-F1. The official PrivateTest partition was not used for model selection or evaluation.

All models were evaluated on PublicTest. Performance was measured using accuracy, Macro-F1, loss, and top-5 accuracy. GPU inference benchmarks measured latency and throughput at batch sizes of 1 and 64.

## 2. Model comparison

| Model | PublicTest Accuracy | Macro-F1 | Top-5 Accuracy |
|---|---:|---:|---:|
| Baseline CNN, augmentation | 53.83% | 43.02% | 96.77% |
| Baseline CNN, no augmentation | 58.04% | 49.46% | 98.27% |
| CustomNet Swish | **61.55%** | **54.31%** | **98.55%** |
| MobileNetV2, fine-tuned | 54.30% | 46.09% | 97.46% |

CustomNet Swish achieved the strongest overall classification results. Compared with the augmented baseline, it improved accuracy by 7.72 percentage points and Macro-F1 by 11.29 percentage points. It also outperformed the non-augmented baseline by 3.51 percentage points in accuracy and 4.85 percentage points in Macro-F1.

The augmented baseline performed worse than the non-augmented baseline in this experiment. This suggests that the selected augmentation configuration may have introduced transformations that were not consistently beneficial for this dataset.

## 3. Customization and ablation experiments

### Activation function comparison

| Configuration | Accuracy | Macro-F1 |
|---|---:|---:|
| Augmented baseline CNN (ReLU) | 53.83% | 43.02% |
| CustomNet ReLU | 57.90% | 52.00% |
| CustomNet Swish | **61.55%** | **54.31%** |
| CustomNet HardSwish | 58.71% | 52.67% |

Swish produced the strongest results among the tested activation configurations. HardSwish also improved upon ReLU, but did not match Swish.

### Loss function comparison

| Loss function | Accuracy | Macro-F1 | Top-5 Accuracy |
|---|---:|---:|---:|
| Cross-entropy | **61.55%** | **54.31%** | **98.55%** |
| Label smoothing, ε = 0.1 | 61.44% | 53.96% | 98.24% |
| Focal loss, γ = 2 | 59.43% | 51.94% | 98.50% |

Standard cross-entropy produced the strongest accuracy and Macro-F1. Label smoothing performed similarly, while focal loss did not improve the overall classification results. Loss values are not directly compared across these different loss functions because they represent different objectives.

### Architecture comparison

| Architecture | Parameters | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Residual + SE | 502,552 | **61.55%** | **54.31%** |
| Residual, no SE | 499,626 | 59.99% | 51.79% |
| No residual, SE | 308,117 | 59.13% | 52.46% |
| Neither | 305,191 | 58.79% | 50.94% |

The combination of residual connections and SE blocks produced the strongest results. The comparison suggests that both components contributed to improved performance, with their combination achieving the highest measured accuracy and Macro-F1.

## 4. Model size and inference performance

The following benchmarks were collected using TensorFlow 2.21.0 on a GPU-enabled environment.

| Model | Size | Parameters | Batch 1 Latency | Batch 64 Latency/Image |
|---|---:|---:|---:|---:|
| Baseline CNN | 3.60 MB | 305,191 | 1.926 ms | 0.073 ms |
| CustomNet Swish | 5.95 MB | 502,552 | 2.426 ms | 0.157 ms |
| MobileNetV2 Frozen | 9.29 MB | 2,266,951 | 5.252 ms | 1.272 ms |
| MobileNetV2 Fine-tuned | 9.21 MB | 2,266,951 | 5.374 ms | 1.270 ms |

The baseline CNN provided the fastest inference and smallest model size. CustomNet Swish required approximately 26% more single-image inference time than the baseline, while delivering substantially better classification performance.

MobileNetV2 had the largest parameter count and highest inference latency. Fine-tuning did not materially change inference speed compared with the frozen version. These measurements reflect the tested GPU environment and should not be interpreted as CPU or mobile-device performance.

## 5. Error analysis

The selected CustomNet Swish model achieved an overall PublicTest accuracy of 61.55% and Macro-F1 of 54.31%. Its class-level performance was uneven.

Happy was classified most successfully, with an F1-score of 0.84. Surprise also performed relatively well, with an F1-score of 0.75. Neutral achieved an F1-score of 0.56, while angry and sad achieved 0.55 and 0.52 respectively.

Fear was more difficult to classify, with an F1-score of 0.36. Disgust was the weakest category, with an F1-score of 0.23 and recall of 0.14. The relatively small disgust class, which contained only 56 PublicTest examples, may contribute to this result.

These findings indicate that class imbalance and visual similarities between expressions remain important challenges. Future work should investigate targeted improvements for underrepresented classes, more carefully calibrated augmentation, and additional error analysis using the confusion matrix.

## 6. Conclusion and recommendations

CustomNet Swish was selected as the best-performing model based on validation Macro-F1 and its subsequent PublicTest results. Its combination of Swish activation, residual connections, and SE blocks provided the strongest classification performance among the completed experiments.

The baseline CNN remains a practical option when minimizing model size and inference latency is the primary objective. However, CustomNet Swish offers a stronger balance between predictive performance and computational cost. MobileNetV2 demonstrates the potential of transfer learning but did not outperform the customized CNN in these experiments.

Future improvements should prioritize minority-class recognition, particularly disgust and fear, while preserving performance on the better-classified categories. Additional experiments with multiple random seeds, class-aware training strategies, and more extensive error analysis would help establish whether the observed improvements generalize consistently.

**Final selected model:** CustomNet Swish with cross-entropy loss, residual connections, and squeeze-and-excitation blocks.

**Final PublicTest results:** 61.55% accuracy, 54.31% Macro-F1, and 98.55% top-5 accuracy.

**Evaluation boundary:** The official PrivateTest partition was not evaluated.