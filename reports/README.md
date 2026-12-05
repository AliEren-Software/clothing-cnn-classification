# Report inventory

| Available figure | Purpose |
|---|---|
| [Fashion-MNIST samples](figures/fashion_mnist_samples.png) | One original image per class |
| [Class distribution](figures/class_distribution.png) | Class balance in the dataset |
| [Augmentation examples](figures/augmentation_samples.png) | Original and randomly translated training inputs |

The [split manifest](../splits/split_manifest.json) and [leakage report](../splits/leakage_report.json) contain the data checks. The [executed lab](../notebooks/01_member2_lab.ipynb) contains the model and dropout checks.

Official training curves and validation summaries will come from each completed run. The final comparison needs approved checkpoints, same-device efficiency measurements and Member 3's held-out test results. [Benchmark protocol](../docs/BENCHMARK_PROTOCOL.md)
