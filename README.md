# Clothing Image Classification with Compact CNN Architectures

## Project Overview

This project investigates clothing image classification using compact convolutional neural networks and transfer learning. The main objective is to compare classification performance, model complexity, and computational efficiency across different CNN architectures.

## Dataset

Fashion-MNIST is used as the main dataset.

- Total images: 70,000
- Image size: 28 × 28 pixels
- Number of classes: 10
- Training samples: 50,000
- Validation samples: 10,000
- Test samples: 10,000
- Random seed: 42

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

## Robustness Analysis

Models will be evaluated under Gaussian noise and image translation to investigate their robustness.

## Technologies

Python, TensorFlow, Keras, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Streamlit.

## Team Responsibilities

| Member | Responsibilities |
|---|---|
| Member 1 | Dataset, preprocessing, Standard CNN, MobileNetV2 |
| Member 2 | Repository, Separable CNN, EfficientNetB0, benchmarking |
| Member 3 | ResNet50, evaluation, robustness analysis, demo |

## Project Status

Member 2 completed all five official Fashion-MNIST training runs on the shared split. At the selected checkpoints, validation Macro-F1 reached **0.7231** for E02, **0.8922** for frozen EfficientNetB0 (E05), and **0.9162** after fine-tuning (E06). The depth and dropout controls reached **0.8237** (A03) and **0.7439** (A04).

Member 1 can now compare E01 with E02. Member 3 can load E02, E05 and E06 for validation checks. Final held-out testing and the common latency benchmark remain pending. See the [results table and curves](reports/README.md), [checkpoint handoff](docs/TEAM_HANDOFF.md), [project progress](docs/PROJECT_PROGRESS.md) and [contribution log](CONTRIBUTIONS.md).

## Running the project

1. Follow the [local setup and test commands](docs/MEMBER2_GUIDE.md#run-locally). The full test suite downloads Fashion-MNIST on first use. The synthetic smoke command works offline after dependencies are installed.
2. Open the [executed model and dropout lab](notebooks/01_member2_lab.ipynb) to inspect the development results.
3. Follow [Colab setup](docs/COLAB_SETUP.md) and open the [training notebook](notebooks/02_member2_training.ipynb). Select E02 to reproduce the scratch baseline. A03 adds a convolution block and A04 sets dropout to zero. E06 starts from the best E05 checkpoint.
4. Exchange approved artifacts following the [team handoff](docs/TEAM_HANDOFF.md), then run the [benchmark notebook](notebooks/04_benchmark.ipynb) on one device.

The [data contract](docs/DATA_CONTRACT.md) describes preprocessing and split validation. The [report inventory](reports/README.md) links to available figures and explains which outputs remain pending.

## References

- Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist
- Keras Applications: https://keras.io/api/applications/
