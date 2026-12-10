# Benchmark protocol

The [published session](../reports/benchmark/benchmark_results.csv) compares E01–E08 on a Tesla T4. A03 and A04 are controlled ablations. Use [notebook 04](../notebooks/Ali_Eren_Uysal/04_Model_Size_and_Latency.ipynb) to reproduce the comparison on Colab.

## Local registry

Run `python -m scripts.prepare_models` first. Create a registry next to the full one so the relative paths still resolve. Run the following in Python from the project root.

```python
import json
from pathlib import Path
from src.benchmark import IDS, benchmark_registry

folder = Path("all models")
all_runs = json.loads((folder / "registry.json").read_text())
registry = folder / "benchmark_registry.json"
registry.write_text(json.dumps({e: all_runs[e] for e in IDS}, indent=2))
frame, missing = benchmark_registry(registry, Path("development/benchmark"))
assert not missing, missing
print(frame)
```

## Measurement

1. Run the example above from the repository root. Use a new output directory for later sessions. The Colab notebook supplies a unique folder. Published sessions are independent. Remeasure all available models together to add a directly comparable row.
2. Load each native Keras file with compilation disabled, verify its digest, shapes, precision and parameter totals, then place a deterministic batch of one black image at the model's native resolution on the selected device. Incompatible metadata aborts the report. Missing entries, metadata files and checkpoints appear in the missing list.
3. Use one TensorFlow process, float32 and an identical compiled inference function with `training=False`. Trace outside the timing loop and perform 20 synchronized warm-ups. Measure at least 100 individual forward passes with a monotonic nanosecond clock. Each measurement ends after `.numpy()` synchronizes execution and materializes the output on the host. External preprocessing, augmentation, file loading, input construction and warm-up are excluded. Internal model preprocessing stays inside the graph.
4. Report mean, median, population standard deviation and P95 in milliseconds. Record the actual device, CPU, TensorFlow, Keras, Python, package versions, batch size, input shape and procedure. Model size uses actual native checkpoint bytes including serialized optimizer state when present. One MB is 1,000,000 bytes. Training duration comes from the producing run.
5. Read `benchmark_results.csv`, `benchmark_metadata.json`, `latency_comparison.png`, `parameter_comparison.png` and `model_size_comparison.png`. Model-size and latency plots only include measured checkpoints. Figures label the median latency. Never pool separate Colab hardware or environment sessions into a directly comparable latency table. Re-run the registry on one device for final publication.
