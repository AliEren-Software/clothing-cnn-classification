# Member 2 guide

Member 2 owns E02, E05, E06, the A03/A04 controlled variants, shared training support and inference benchmarking. Member 1 supplies the data pipeline and E01/E03/E04. Member 3 supplies E07/E08 and owns clean-test evaluation, robustness and the demo.

## Architectures and experiment controls

| ID | Model and change | Adam LR | Batch | Epoch ceiling |
|---|---|---:|---:|---:|
| E02 | Two separable blocks with 32 and 64 filters, dropout 0.3 | 0.001 | 64 | 15 |
| E05 | Frozen ImageNet EfficientNetB0 and new head | 0.001 | 64 | 15 |
| E06 | Best E05 checkpoint, final MBConv and top convolution unfrozen | 0.00001 | 32 | 10 |
| A03 | E02 with a third 128-filter block | 0.001 | 64 | 15 |
| A04 | E02 with dropout 0.0 | 0.001 | 64 | 15 |

Each separable block has a same-padded 3 × 3 depthwise-separable convolution, unit depth multiplier, bias, ReLU and a 2 × 2 max pool with stride 2. Global average pooling, a 64-unit ReLU dense layer, dropout and a ten-class softmax complete the model. E02 has 7,283 parameters. The corresponding test fixture that replaces the separable convolutions with standard convolutions has 23,626. Confirm the shared architecture with Member 1 when E01 arrives. A03 changes the last spatial feature map from 7 × 7 × 64 to 3 × 3 × 128 and changes the parameter budget. Both quantities are recorded per run.

EfficientNet uses 96 × 96 RGB inputs in [0,255], built-in rescaling, global average pooling, dropout 0.3 and ten softmax outputs. E05 trains the dense head. E06 loads the selected E05 weights, enables the block7a group and top convolution, keeps every batch normalization layer frozen, calls the backbone in inference mode and compiles with a fresh Adam optimizer. The run records the parent ID. Failed ImageNet downloads stop the official run. [Keras transfer-learning guide](https://keras.io/guides/transfer_learning/)

## Run locally

Use an installed Python version compatible with the TensorFlow versions in `requirements.txt` and the default Keras backend. On Windows, use 64-bit Python. Run from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.smoke_test_member2
```

The smoke command exercises all five stages with deterministic synthetic tensors and offline EfficientNet weights. It writes only under `development/`. On Colab, the notebook uses the runtime's Python. See [Colab setup](COLAB_SETUP.md).

## Official commands

```bash
python -m scripts.train_member2 E02 --manifest splits/split_manifest.json
python -m scripts.train_member2 E05 --manifest splits/split_manifest.json
python -m scripts.train_member2 E06 --manifest splits/split_manifest.json --parent-metadata runs/E05/<run-id>/metadata.json
python -m scripts.train_member2 A03 --manifest splits/split_manifest.json
python -m scripts.train_member2 A04 --manifest splits/split_manifest.json
```

Replace the parent path with the selected E05 run. Use `--output` for the active root and `--persist` for a separate Google Drive or backup root. Local CPU official runs require `--allow-cpu`. Batch size, learning rate and epoch limits accept explicit CLI overrides. The resolved configuration is saved. Compare A03/A04 separately against E02. Reuse an E02 baseline only after matching its split hashes, pipeline revision, augmentation, initialization seed, software and hardware, precision, selection rule and training settings. Rerun the baseline on the same conditions if any differ. Choose controls before inspecting test metrics.

## Run record and handoff

Each invocation creates a fresh UTC timestamp and random suffix. The run folder `runs/<experiment>/<run-id>/` holds the resolved config, environment and provenance metadata, epoch CSV and JSON, summary, training curves, model summary, layer list and TensorBoard logs. The best model is `checkpoints/<experiment>/<run-id>.keras`, relative to the same root. Development uses the same layout under a separate root. Interrupted runs retain the available checkpoint and logs and have incomplete status. Start a new run after interruption.

Training accepts only train and validation datasets. Sparse categorical cross-entropy uses softmax probabilities. The ten-class confusion matrix accumulates all validation examples each epoch. Macro-F1 gives absent classes zero. Higher validation Macro-F1 selects the checkpoint, with lower validation loss breaking exact ties. Three consecutive epochs without a strict F1 increase stop training. Restoration uses the selected checkpoint. Training duration measures wall time inside compilation, fitting, callbacks and restoration, including checkpoint persistence when enabled. Compare durations with the same persistence policy.

Use `tf.keras.models.load_model(path, compile=False)` for evaluation. Import `src.callbacks` first when restoring the compiled custom metric. Member 3 receives ordered softmax scores and the class mapping in [the data contract](DATA_CONTRACT.md). The benchmark consumes approved metadata and checkpoint pairs following [the benchmark protocol](BENCHMARK_PROTOCOL.md).
