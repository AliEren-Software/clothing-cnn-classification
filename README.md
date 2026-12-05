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

Under development.

Member 2 training, controlled experiments and benchmarking are available on
the feature branch. Start with the [Member 2 guide](docs/MEMBER2_GUIDE.md),
[Colab setup](docs/COLAB_SETUP.md), [data contract](docs/DATA_CONTRACT.md)
and [benchmark protocol](docs/BENCHMARK_PROTOCOL.md).

## References

- Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist
- Keras Applications: https://keras.io/api/applications/
