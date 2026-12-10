# Clothing Image Classification with Compact CNN Architectures

**Ömer Burak Çakar · Ali Eren Uysal · Eda Özbey**

Deep Learning · Topic 05 · Fashion-MNIST · 10 December 2026

[Final project report (PDF)](reports/Fashion_MNIST_Project_Report.pdf) · [Results and figures](reports/README.md) · [Notebooks](notebooks/README.md) · [Contributions](CONTRIBUTIONS.md) · [Run the demo](#run-the-demo)

We compared two CNNs trained from scratch with three ImageNet backbones. Each pretrained network was evaluated with a frozen backbone and again after fine-tuning. Two additional experiments isolated the effects of depth and dropout in the separable CNN.

**Fine-tuned MobileNetV2 (E04)** was selected for the demo by validation macro-F1 (0.9165). It classified 90.33% of the held-out images correctly. In a separate benchmark with a fixed input, its median latency was 5.078 ms on a Tesla T4. Fine-tuned ResNet50 (E08) had the highest test accuracy at 90.80%. The 0.47 percentage point difference comes from a single seed. The test scores did not determine model selection.

## Results

Each ID links to its training record. Validation and test macro-F1 give equal weight to all ten classes. Size is the serialized Keras checkpoint in decimal MB. Median latency covers a single forward pass at batch size one. The benchmark covered the eight main experiments.

| ID | Architecture and setting | Validation F1 | Test accuracy | Test F1 | MB | Median ms |
|---|---|---:|---:|---:|---:|---:|
| [E01](runs/E01/20261205T102821Z-2f22ff19baad/metadata.json) | Standard CNN | 0.8093 | 81.02% | 0.8036 | 0.327 | 0.989 |
| [E02](runs/E02/20261205T100426Z-51b9e698061b/metadata.json) | Separable CNN | 0.7231 | 73.50% | 0.7209 | 0.134 | 1.068 |
| [E03](runs/E03/20261205T113601Z-335d20ec66d2/metadata.json) | MobileNetV2 · frozen | 0.8839 | 87.53% | 0.8764 | 9.774 | 4.971 |
| [E04](runs/E04/20261205T115055Z-a2a5920c2619/metadata.json) | MobileNetV2 · fine-tuned | 0.9165 | 90.33% | 0.9030 | 16.804 | 5.078 |
| [E05](runs/E05/20261205T101326Z-9eeb7337bb50/metadata.json) | EfficientNetB0 · frozen | 0.8922 | 88.43% | 0.8848 | 17.198 | 7.881 |
| [E06](runs/E06/20261205T103253Z-0ad76008ed96/metadata.json) | EfficientNetB0 · fine-tuned | 0.9162 | 90.46% | 0.9043 | 26.168 | 7.855 |
| [E07](runs/E07/20261209T182210Z-67a91b56526f/metadata.json) | ResNet50 · frozen | 0.8801 | 87.07% | 0.8700 | 95.264 | 11.436 |
| [E08](runs/E08/20261209T184248Z-87e5a81b335a/metadata.json) | ResNet50 · fine-tuned | 0.9109 | 90.80% | 0.9074 | 130.938 | 8.382 |
| [A03](runs/A03/20261205T112222Z-fe0d4417921e/metadata.json) | Separable CNN · third block | 0.8237 | 82.40% | 0.8167 | — | — |
| [A04](runs/A04/20261205T112849Z-41e83f6d27f7/metadata.json) | Separable CNN · no dropout | 0.7439 | 75.09% | 0.7369 | — | — |

- **Convolution type.** Replacing standard convolutions with separable ones reduced parameter count from 23,626 to 7,283. Test macro-F1 fell by 0.0827 and median latency rose slightly on this GPU.
- **Depth and dropout.** Adding a third block (A03) raised test macro-F1 from 0.7209 to 0.8167. Removing dropout alone (A04) raised it to 0.7369 with the same parameter count.
- **Robustness.** At Gaussian noise σ = 0.10, E06 retained the highest absolute macro-F1 (0.6754). A03 had the smallest decline from its clean score (0.1507). A two-pixel shift changed every score by less than 0.014.

[Held-out test metrics](reports/evaluation/test/results.csv) · [Validation metrics](reports/evaluation/validation/results.csv) · [Robustness](reports/robustness/test/robustness_summary_macro_f1.csv) · [Benchmark](reports/benchmark/benchmark_results.csv)

## Data and training

The original 60,000 Fashion-MNIST training images were stratified by class into 50,000 training and 10,000 validation examples with seed 42. The official 10,000 test images stayed separate. Training used random translations of up to 10% per axis. The [data contract](docs/DATA_CONTRACT.md) describes the input range for each network and the [leakage report](splits/leakage_report.json) records exact-image checks.

Scratch and frozen runs used Adam with a learning rate of 0.001, batch size 64 and up to 15 epochs. Fine-tuning started from the selected frozen checkpoint, with a learning rate of 0.00001, batch size 32 and up to 10 epochs. The [experiment files](configs/experiments) and [training settings](configs/training.json) specify the full configurations.

## Authors and notebooks

| Author | Work |
|---|---|
| [Ömer Burak Çakar](notebooks/Omer_Burak_Cakar) | Dataset, split checks, preprocessing, Standard CNN and MobileNetV2 |
| [Ali Eren Uysal](notebooks/Ali_Eren_Uysal) | Shared training pipeline, Separable CNN, EfficientNetB0, ablations and benchmarking |
| [Eda Özbey](notebooks/Eda_Ozbey) | ResNet50, common evaluation, error analysis, robustness and Streamlit demo |

For a guided review, open the [notebook index](notebooks/README.md). The [Colab guide](docs/COLAB_SETUP.md) explains how to load the submitted code and weights. The [reproduction guide](docs/REPRODUCIBILITY.md) covers local tests, training and evaluation.

## Run the demo

Run the commands from the folder containing `requirements.txt`. If you cloned the repository, download the checkpoint archive and place it in `all models/` without extracting it. On first launch, the app prepares the checkpoints and creates the model registry as needed. The first use of a Fashion-MNIST example may download the dataset. [Download `model_repository.zip` from Release v1.0.0](https://github.com/AliEren-Software/clothing-cnn-classification/releases/download/v1.0.0/model_repository.zip) · [Model archive layout](all%20models/README.md)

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

Open the [local demo](http://127.0.0.1:8501). Click **Try a test image** or use **Upload a photo**. Use the model selector to see a single prediction, or click **Apply all models** to compare E01–E08 on the same image. Expand a model row to see scores for all ten classes. Correctness indicators appear for Fashion-MNIST test images with a known label. Select **Select single mode** to return to one model.

Press **Ctrl+C** in the terminal to stop the server. For an existing Windows or Apple Silicon environment, run the last line of its code block to start the demo again.

If port 8501 is busy, change `--server.port 8501` to `--server.port 8502` and open [port 8502](http://127.0.0.1:8502). With Docker, change the published port to `-p 127.0.0.1:8502:8501`.

## References

- Xiao, Rasul and Vollgraf (2017). [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist).
- Sandler et al. (2018). [MobileNetV2](https://arxiv.org/abs/1801.04381).
- Tan and Le (2019). [EfficientNet](https://arxiv.org/abs/1905.11946).
- He et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- [Keras Applications](https://keras.io/api/applications/) supplied the ImageNet backbones.
