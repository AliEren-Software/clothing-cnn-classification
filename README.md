# Clothing Image Classification with Compact CNN Architectures

## Project Overview

This project investigates clothing image classification using compact convolutional neural networks (CNNs) and transfer learning. The main objective is to compare classification performance, model complexity, and computational efficiency across different CNN architectures.

The project compares standard and depthwise-separable convolutions, examines network depth and dropout, and evaluates ImageNet-pretrained architectures with frozen backbones and fine-tuning. Models use a shared Fashion-MNIST data split to support reproducible comparisons.

Member 3 can start with the delivered checkpoints and run a first validation batch using the [handoff walkthrough](#member-3-handoff).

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

Member 2 trained five configurations on the shared split with seed 42 and selected each checkpoint by validation Macro-F1. Both metrics below come from the selected epoch. The common held-out test comparison is a separate deliverable.

| ID | What changed | Selected epoch / epochs run | Validation accuracy | Validation Macro-F1 |
|---|---|---:|---:|---:|
| E02 | Separable CNN trained from scratch, 32/64 filters, dropout 0.3 | 14 / 15 | 73.61% | 0.7231 |
| E05 | ImageNet EfficientNetB0 backbone frozen, classifier head trained | 8 / 11 | 89.19% | 0.8922 |
| E06 | Fine-tuned the selected E05 checkpoint with BatchNormalization frozen | 9 / 10 | 91.66% | 0.9162 |
| A03 | Added a third block with 128 filters to E02 | 15 / 15 | 83.15% | 0.8237 |
| A04 | Set E02 dropout to 0.0 | 11 / 14 | 75.68% | 0.7439 |

E02, E05, A03 and A04 used Adam with a learning rate of 0.001 and batch size 64. E06 used 0.00001 and batch size 32. Fine-tuning improved EfficientNetB0 validation Macro-F1 by 0.0240 in these runs. The [results inventory](reports/README.md) links each row to its metadata, parameter count, training duration and learning curves.

## Member 3 handoff

### Inside the delivery archive

Extract `member 1 and 2 models.zip`. Inside the resulting `member 1 and 2 models/` folder, extract each of these four ZIP files into its containing directory. The repository supplies the code and shared split indices.

| Inner ZIP (relative to the delivery folder) | Contents and use |
|---|---|
| `member 1 models/E01_Standard_CNN_Final.zip` | Standard CNN checkpoint, training records and held-out test report. Use E01 as the baseline for the E01/E02 comparison. |
| `member 1 models/E03_MobileNetV2_Frozen_Final.zip` | Frozen MobileNetV2 checkpoint, training records and held-out test report. E03 is the starting checkpoint for E04. |
| `member 1 models/E04_MobileNetV2_FineTuning_Final.zip` | Fine-tuned MobileNetV2 checkpoint, training records and held-out test report. Compare E04 with E03 to measure the effect of fine-tuning. |
| `member 2 models/member2_models.zip` | Contains `member2/` with five checkpoints and their training and validation records. Use E02/E05/E06 in the main comparison and A03/A04 in the depth and dropout study. |

Each experiment has a model under `checkpoints/<experiment>/<run-id>.keras` and its records under `runs/<experiment>/<run-id>/`. For Member 2 these paths start inside `member2/`. Keep the two directories together so each metadata record points to the correct model.

| File in the delivery | What to use it for |
|---|---|
| `<run-id>.keras` | Load the trained model for predictions, held-out evaluation or timing. |
| `metadata.json` | Identify the run, data split and class order. Use the checkpoint path and SHA-256 to verify the model copy. |
| `summary.json` | Look up the selected epoch, validation scores, parameter counts and training duration for the comparison table. |
| `config.json` | Check the training settings, including learning rate, batch size and epoch budget. |
| `history.csv`, `history.json` | Read per-epoch training and validation metrics in a spreadsheet or analysis script. |
| `training_curves.png` | Inspect learning curves or include the figure in the report. |
| `model_summary.txt`, `trainable_layers.json` | Inspect the architecture and identify which layers were trainable during that run. |
| `tensorboard/train/`, `tensorboard/validation/` | Open the event logs in TensorBoard to compare training and validation over time. |
| `test_metrics.json` (Member 1) | Read the official test sample count, accuracy and macro-F1 for E01/E03/E04. |
| `test_classification_report.txt` (Member 1) | Read precision, recall, F1 and support for each clothing class. |
| `test_confusion_matrix.png` (Member 1) | Inspect which pairs of clothing classes the model confused on the test set. |

**E03/E04 metadata correction.** The archived records still identify Member 2 and describe inputs in [0, 255]. Credit both MobileNetV2 runs to Member 1. For inference, pass raw Fashion-MNIST batches to `preprocess_images(images, "mobilenet_v2")`, which produces 96 × 96 RGB inputs in [-1, 1]. See the [shared preprocessing implementation](src/preprocessing.py).

### First validation batch and remaining work

1. **Locate E02.** After extraction, open `member 2 models/member2/` and confirm it contains both `checkpoints/E02/` and `runs/E02/`. The [handoff table](docs/TEAM_HANDOFF.md) lists the selected E02, E05 and E06 run IDs.
2. **Try E02 on one validation batch.** From the repository root in the configured environment, run the example below. In Colab, mount Drive and set `root` to the actual location of the delivered `member2` folder. The example verifies the checkpoint against its saved SHA-256, loads the selected model and prints the predicted and true clothing class for one image.

```python
import hashlib
import json
from pathlib import Path

from tensorflow import keras
from src.member2_data import get_datasets

root = Path("/content/drive/MyDrive/member 1 and 2 models/member 2 models/member2")
record = root / "runs/E02/20261205T100426Z-51b9e698061b/metadata.json"
meta = json.loads(record.read_text(encoding="utf-8"))
checkpoint = root / meta["checkpoint"]
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == meta["checkpoint_sha256"]

model = keras.models.load_model(checkpoint, compile=False)
_, validation, _ = get_datasets(meta["model"], batch_size=64, seed=42)
images, labels = next(iter(validation))
scores = model(images, training=False).numpy()
assert scores.shape == (len(labels), len(meta["class_names"]))
print("Predicted", meta["class_names"][scores[0].argmax()])
print("Actual", meta["class_names"][int(labels[0])])
```

3. **Prepare E07 and E08.** Train the frozen ResNet50 baseline on the shared training split, select its best checkpoint by validation Macro-F1, then fine-tune that checkpoint for E08. Use the ResNet50 preprocessing in [src/preprocessing.py](src/preprocessing.py). Save the selected weights, run IDs, metadata and E08 parent checkpoint reference for Member 2. The ResNet50, common evaluation, robustness and demo files on this revision are placeholders for Member 3's implementation.
4. **Build the common test table.** With checkpoint selection complete, evaluate E01–E08 on the official 10,000 test images in source order. Apply each model's own preprocessing without training augmentation. Save the experiment ID, run ID, test accuracy, macro-F1, class-wise precision/recall/F1 and confusion matrix. Use Member 1's delivered reports to cross-check E01/E03/E04. Use A03/A04 for the separate depth and dropout comparison against E02.
5. **Finish robustness, benchmark and demo.** Evaluate the selected checkpoints under the shared noise and translation settings and compare with their clean test scores. Give Member 2 the approved E07/E08 metadata and checkpoints so all eight models can be timed on one device under the [benchmark protocol](docs/BENCHMARK_PROTOCOL.md). Use the selected model's preprocessing and recorded class order in the demo. Place the common tables and figures under `reports/` for the final report.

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

## Trained Models and Demo

Place the team's `model_repository.zip` in `all models/` and keep it zipped. Run the commands below from the repository root, where `requirements.txt` is located. The first page load extracts the models, verifies their checkpoint checksums and creates `all models/registry.json`. [Model archive layout](all%20models/README.md)

### Windows (PowerShell)

Install 64-bit Python and add it to `PATH`. Check the installed version with `python --version`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run demo/demo.py --server.address 127.0.0.1 --server.port 8501
```

### macOS (Terminal)

On Apple Silicon, use a native `arm64` Python installation. Check the interpreter with `python3 -c 'import platform; print(platform.machine())'`. [TensorFlow package files](https://pypi.org/project/tensorflow/2.21.0/#files)

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run demo/demo.py --server.address 127.0.0.1 --server.port 8501
```

On an Intel Mac, run the demo in a Linux container. The TensorFlow versions in `requirements.txt` provide Linux x86-64 wheels. Start Docker Desktop, then run this from the repository root. [TensorFlow installation guide](https://www.tensorflow.org/install/pip) · [Docker run reference](https://docs.docker.com/engine/containers/run/)

```bash
docker run --rm --init --platform linux/amd64 -p 127.0.0.1:8501:8501 \
  -v "$PWD:/project" -w /project python:3 \
  sh -c 'python -m pip install -r requirements.txt && exec python -m streamlit run demo/demo.py --server.address 0.0.0.0 --server.port 8501 --server.headless true'
```

### Open and stop the demo

The installed Python version must be compatible with the TensorFlow versions in `requirements.txt`. If installation fails, check the supported Python versions for your platform in the [TensorFlow installation guide](https://www.tensorflow.org/install/pip).

Open the [local demo](http://127.0.0.1:8501) and choose **Upload an image** or **Random Fashion-MNIST test image**. Press **Ctrl+C** in the terminal to stop the server. For an existing Windows or Apple Silicon environment, run the last line of its code block to start the demo again.

If port 8501 is busy, change `--server.port 8501` to `--server.port 8502` and open [port 8502](http://127.0.0.1:8502). With Docker, change the published port to `-p 127.0.0.1:8502:8501`.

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
