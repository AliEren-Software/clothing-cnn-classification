# Benchmark protocol

Benchmark E01–E08 together in one idle runtime, with training stopped. A03/A04 belong to the controlled study. Use one approved checkpoint per experiment. Approval is explicit registry membership after review of a completed official run.

## Registry and metadata

Copy `configs/benchmark_registry.json` to `ClothingCNN/benchmark/registry.json`. Replace the null entries as checkpoints become available. Each value is the absolute or registry-relative path to a completed run's metadata. For example:

```json
{"E02": "../member2/runs/E02/<approved-run-id>/metadata.json"}
```

Use a separate artifact root per team member if desired. Each root contains `runs/<id>/<run-id>/metadata.json` and the checkpoint path recorded relative to that root. Member 1 and Member 3 can provide the same schema. Required fields are `experiment_id`, `run_id`, `model`, `status="completed"`, `mode="official"`, `precision="float32"`, `input_shape` (H,W,C), `split.sha256` (approved manifest digest), `checkpoint`, `checkpoint_sha256`, `total_params`, `trainable_params` and positive `training_seconds`. Preserve the trainability counts at the training stage that produced the checkpoint. Reuse the same manifest file across the team.

## Measurement

1. Run `python -m scripts.benchmark_models --registry <registry.json> --output reports/benchmark` from the repository root. Use a new output directory for later sessions. The Colab notebook supplies a unique folder. Published sessions are independent. Remeasure all available models together to add a directly comparable row.
2. Load each native Keras file with compilation disabled, verify its digest, shapes, precision and parameter totals, then place a deterministic batch of one black image at the model's native resolution on the selected device. Incompatible metadata aborts the report. Missing entries, metadata files and checkpoints appear in the missing list.
3. Use one TensorFlow process, float32 and an identical compiled inference function with `training=False`. Trace outside the timing loop and perform 20 synchronized warm-ups. Measure at least 100 individual forward passes with a monotonic nanosecond clock. Each measurement ends after `.numpy()` synchronizes execution and materializes the output on the host. External preprocessing, augmentation, file loading, input construction and warm-up are excluded. Internal model preprocessing stays inside the graph.
4. Report mean, median, population standard deviation and P95 in milliseconds. Record the actual device, CPU, TensorFlow, Keras, Python, package versions, batch size, input shape and procedure. Model size uses actual native checkpoint bytes including serialized optimizer state when present. One MB is 1,000,000 bytes. Training duration comes from the producing run.
5. Read `benchmark_results.csv`, `benchmark_metadata.json`, `latency_comparison.png`, `parameter_comparison.png` and `model_size_comparison.png`. Model-size and latency plots only include measured checkpoints. Figures label the median latency. Never pool separate Colab hardware or environment sessions into a directly comparable latency table. Re-run the registry on one device for final publication.
