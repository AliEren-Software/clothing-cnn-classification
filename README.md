# Clothing Image Classification with Compact CNN Architectures

## Project Overview

This project investigates clothing image classification using compact convolutional neural networks (CNNs) and transfer learning. The main objective is to compare classification performance, model complexity, and computational efficiency across different CNN architectures.

The project compares standard and depthwise-separable convolutions, examines network depth and dropout, and evaluates ImageNet-pretrained architectures with frozen backbones and fine-tuning. Models use a shared Fashion-MNIST data split to support reproducible comparisons.

## Dataset

Fashion-MNIST is used as the main dataset.

- Total images: **70,000**
- Original image size: **28 x 28 pixels**, grayscale
- Number of classes: **10**
- Training samples: **50,000**
- Validation samples: **10,000**
- Test samples: **10,000** (official held-out test set)
- Random seed: **42**

The 60,000-image original training set is divided into stratified training and validation partitions. The official 10,000-image test set is kept separate. The data pipeline checks class distribution, label validity, duplicate samples, and train/validation/test leakage. Approved split indices and the manifest are shared across experiments.

### Preprocessing and Augmentation

| Architecture | Input Shape | Preprocessing |
|---|---|---|
| Standard CNN / Separable CNN | 28 x 28 x 1 | Float32 pixel values in [0, 1] |
| MobileNetV2 | 96 x 96 x 3 | Resize, grayscale-to-RGB, MobileNetV2 normalization to [-1, 1] |
| EfficientNetB0 | 96 x 96 x 3 | Resize, grayscale-to-RGB; pixel values in [0, 255], with model-internal rescaling |

Training augmentation uses random translations (up to 10% horizontally and vertically). Augmentation is applied to training data only, not to validation or test data.

The [data contract](docs/DATA_CONTRACT.md) describes the shared split, preprocessing rules, and input validation.

## Models

| ID | Architecture | Training Strategy |
|---|---|---|
| E01 | Standard CNN | From Scratch |
| E02 | Separable CNN | From Scratch |
| E03 | MobileNetV2 | Frozen Backbone |
| E04 | MobileNetV2 | Fine-tuning |
| E05 | EfficientNetB0 | Frozen Backbone |
| E06 | EfficientNetB0 | Fine-tuning |
| E07 | ResNet50 | Frozen Backbone |
| E08 | ResNet50 | Fine-tuning |

Additional experiments investigate the effects of network depth and dropout.

### Member 1 Models: E01, E03, and E04

**E01 — Standard CNN**

- Two `Conv2D` blocks using 32 and 64 filters, each followed by 2 x 2 max pooling.
- Global Average Pooling, `Dense(64)`, `Dropout(0.3)`, and a 10-class softmax output.
- **23,626 total parameters**.
- Trained from scratch using the shared data split and seed 42.
- Adam optimizer with learning rate 0.001, batch size 64, and a maximum of 15 epochs.
- The best checkpoint is selected using validation Macro-F1.

**E03 — MobileNetV2 Frozen**

- ImageNet-pretrained MobileNetV2 feature extractor with the backbone frozen.
- Input images resized to 96 x 96 x 3 and normalized to [-1, 1].
- Global Average Pooling, `Dropout(0.3)`, and a 10-class softmax classification head.
- Only the classification head is trained; the pretrained backbone weights remain frozen.
- Adam optimizer with learning rate 0.001 and batch size 64, for up to 15 epochs.
- Early stopping finished training after 7 epochs; the best checkpoint was selected at **epoch 4** using validation Macro-F1.

**E04 — MobileNetV2 Fine-tuning**

- Initialized from the best E03 checkpoint, not from a newly initialized backbone.
- Selected final MobileNetV2 convolution layers are unfrozen; BatchNormalization layers remain frozen.
- Adam optimizer with learning rate 0.00001, batch size 32, and a maximum of 10 epochs.
- The best checkpoint was selected at **epoch 10** using validation Macro-F1.

## Evaluation Metrics

- Accuracy
- Macro F1-score
- Precision
- Recall
- Confusion Matrix
- Parameter Count
- Model Size
- Inference Latency
- Training Time

Checkpoint selection is based on **validation Macro-F1**. Final classification metrics are measured on the official held-out test set. Inference latency should be compared on the same device under the shared benchmark protocol.

## Experiment Results

### Member 1 — Held-out Test Results

The following results were measured on the official **10,000-image Fashion-MNIST test set**, using the best checkpoint selected on validation data.

| Experiment | Model | Test Accuracy | Test Macro-F1 |
|---|---|---:|---:|
| E01 | Standard CNN | 81.02% | 0.8036 |
| E03 | MobileNetV2 Frozen | 87.53% | 0.8764 |
| E04 | MobileNetV2 Fine-tuning | **90.33%** | **0.9030** |

Fine-tuning improved MobileNetV2 test accuracy by **2.80 percentage points** and test Macro-F1 by **0.0266** compared with the frozen-backbone experiment. Compared with E01, E04 achieved higher classification performance but uses a substantially larger pretrained architecture.

Class-wise classification reports and confusion matrices were generated for E01, E03, and E04. The corresponding best `.keras` checkpoints, run metadata, training histories, and test reports were shared with the team as separate result archives.

### Member 2 — Selected Validation Results

Member 2 completed the official shared-split training runs for E02, E05, E06, and two ablation experiments. The following values are **validation Macro-F1**, not held-out test metrics; they should not be compared directly with the Member 1 test table above.

| Experiment | Description | Best Validation Macro-F1 |
|---|---|---:|
| E02 | Separable CNN | 0.7231 |
| E05 | EfficientNetB0 Frozen | 0.8922 |
| E06 | EfficientNetB0 Fine-tuning | 0.9162 |
| A03 | Depth Ablation | 0.8237 |
| A04 | Dropout Ablation | 0.7439 |

See the [results inventory](reports/README.md) for available training artifacts and figures.

## Robustness Analysis

The project includes robustness evaluation under Gaussian noise and image translation. Common evaluation settings include Gaussian noise standard deviations of 0.05 and 0.10 and translations of 1 and 2 pixels. Results should be reported using the shared protocol and the corresponding approved model checkpoints; no unverified robustness scores are listed here.

## Technologies

Python, TensorFlow, Keras, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, and Streamlit.

## Team Responsibilities

| Member | Responsibilities |
|---|---|
| Member 1 | Dataset, preprocessing, Standard CNN (E01), MobileNetV2 frozen/fine-tuning (E03/E04) |
| Member 2 | Repository, Separable CNN (E02), EfficientNetB0 (E05/E06), benchmarking, depth/dropout ablations |
| Member 3 | ResNet50 (E07/E08), evaluation, robustness analysis, demo |

## Project Status

- **Member 1:** Completed data preparation, E01/E03/E04 implementation, training, held-out test evaluation, and model/result handoff.
- **Member 2:** Completed E02/E05/E06 and A03/A04 training runs; associated run records and figures are available in the repository.
- **Member 3 and team-wide deliverables:** ResNet50 results, cross-model benchmarking, robustness results, demo, and final reporting should be checked against the latest team handoff before marking them complete.

The E01-versus-E02 inference-latency comparison should use the same machine, benchmark settings, and approved checkpoints. Shared benchmark and robustness results are not claimed complete in this README without their corresponding verified records.

For current handoff details and remaining tasks, consult the [team handoff](docs/TEAM_HANDOFF.md), [project progress](docs/PROJECT_PROGRESS.md), [contribution log](CONTRIBUTIONS.md), and [report inventory](reports/README.md).

## Running the Project

1. Follow the [local setup and test commands](docs/MEMBER2_GUIDE.md#run-locally). The full test suite downloads Fashion-MNIST on first use; development smoke tests use synthetic data.
2. Run the repository tests using `python -m pytest tests/ -q`.
3. Open the [Member 2 model and dropout lab](notebooks/01_member2_lab.ipynb) for development examples.
4. Follow the [Colab setup](docs/COLAB_SETUP.md) and use the [training notebook](notebooks/02_member2_training.ipynb) for Member 2 experiments. E02 is the separable scratch model; A03 changes depth; A04 changes dropout; E06 fine-tunes the best E05 checkpoint.
5. E01, E03, and E04 are supported by the shared `src.training.run_experiment` interface and their respective files in `configs/experiments/`. E04 requires the metadata path of the completed best E03 run as `parent_metadata`.
6. Exchange approved checkpoints and metadata according to the [team handoff](docs/TEAM_HANDOFF.md). Run the [benchmark notebook](notebooks/04_benchmark.ipynb) on a single device for comparable latency results.

**Example: Member 1 training entry points** (run from the repository root in a configured environment):

```python
from src.training import run_experiment

e01_metadata = run_experiment("E01")
e03_metadata = run_experiment("E03")
e04_metadata = run_experiment("E04", parent_metadata=e03_metadata)
```

Official runs require the approved split manifest and a supported training environment; development mode is available for synthetic smoke tests. Do not treat development metrics as official Fashion-MNIST results.

## References

- Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist
- Keras Applications: https://keras.io/api/applications/
