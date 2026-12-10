# Local reproduction

Install the dependencies using the [platform instructions](../README.md#run-the-demo). Run from the repository root. In these examples, `python` refers to the environment interpreter, `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on macOS.

## Verify the installation

```bash
python -m pytest tests -q
python -m scripts.prepare_models
```

The tests can download Fashion-MNIST on first use. Preparation reads the model archive and creates `all models/registry.json`. The submission contains ten completed runs. The empty JSON files in `configs` are templates for new registries.

## Evaluate existing weights

```bash
python -m scripts.evaluate_models --registry "all models/registry.json" --split validation --output development/evaluation
python -m scripts.robustness_models --registry "all models/registry.json" --split validation --output development/robustness
python -m scripts.evaluate_models --registry "all models/registry.json" --split test --confirm-locked --output development/evaluation
python -m scripts.robustness_models --registry "all models/registry.json" --split test --confirm-locked --output development/robustness
```

Use a fresh output path for each repetition. The test commands reproduce the fixed selection. Use only validation data to choose checkpoints. See the [benchmark protocol](BENCHMARK_PROTOCOL.md) for the eight-model comparison.

## Train new models

```bash
python -m scripts.train_models E02 --development
python -m scripts.train_models E02 --output development/retraining
```

Development mode checks the pipeline with synthetic data. The second command trains on Fashion-MNIST and expects a GPU unless `--allow-cpu` is supplied. ImageNet initialization may require a download. For fine-tuning, pass `--parent-metadata` with the selected frozen run’s metadata path. The corresponding checkpoint must exist under the same run root. The [source](../src/training.py) validates each parent.

The supplied runs use one seed per configuration. Different runtimes, kernels and hardware may change training outcomes and latency. Compare results using the recorded run IDs and checkpoint hashes.
