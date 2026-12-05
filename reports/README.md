# Report inventory

| Available figure | Purpose |
|---|---|
| [Fashion-MNIST samples](figures/fashion_mnist_samples.png) | One original image per class |
| [Class distribution](figures/class_distribution.png) | Class balance in the dataset |
| [Augmentation examples](figures/augmentation_samples.png) | Original and randomly translated training inputs |

The [split manifest](../splits/split_manifest.json) and [leakage report](../splits/leakage_report.json) contain the data checks. The [executed lab](../notebooks/01_member2_lab.ipynb) contains the model and dropout checks.

## Main experiments

Validation metrics at the epoch selected by Macro-F1. Training time covers the individual stage.

| ID | Best / actual epochs | Macro-F1 | Accuracy | Loss | Parameters | Training (s) | Evidence |
|---|---:|---:|---:|---:|---:|---:|---|
| E02 | 14 / 15 | 0.7231 | 73.61% | 0.7257 | 7,283 | 183.7 | [Metadata](../runs/E02/20261205T100426Z-51b9e698061b/metadata.json) · [Curves](../runs/E02/20261205T100426Z-51b9e698061b/training_curves.png) |
| E05 | 8 / 11 | 0.8922 | 89.19% | 0.2931 | 4,062,381 | 946.0 | [Metadata](../runs/E05/20261205T101326Z-9eeb7337bb50/metadata.json) · [Curves](../runs/E05/20261205T101326Z-9eeb7337bb50/training_curves.png) |
| E06 | 9 / 10 | 0.9162 | 91.66% | 0.2331 | 4,062,381 | 1042.8 | [Metadata](../runs/E06/20261205T103253Z-0ad76008ed96/metadata.json) · [Curves](../runs/E06/20261205T103253Z-0ad76008ed96/training_curves.png) |

## Controlled experiments

Validation metrics at the epoch selected by Macro-F1. Training time covers the individual stage.

| ID | Best / actual epochs | Macro-F1 | Accuracy | Loss | Parameters | Training (s) | Evidence |
|---|---:|---:|---:|---:|---:|---:|---|
| A03 | 15 / 15 | 0.8237 | 83.15% | 0.4448 | 20,275 | 205.0 | [Metadata](../runs/A03/20261205T112222Z-fe0d4417921e/metadata.json) · [Curves](../runs/A03/20261205T112222Z-fe0d4417921e/training_curves.png) |
| A04 | 11 / 14 | 0.7439 | 75.68% | 0.6875 | 7,283 | 160.1 | [Metadata](../runs/A04/20261205T112849Z-41e83f6d27f7/metadata.json) · [Curves](../runs/A04/20261205T112849Z-41e83f6d27f7/training_curves.png) |

All five records identify the same split. Adding a third block increased Macro-F1 by 0.1006 over E02 and added 12,992 parameters. Removing dropout increased Macro-F1 by 0.0208 with the parameter count unchanged. These differences describe one run per configuration.

E06 started from E05's selected epoch 8 checkpoint. Fine-tuning increased validation Macro-F1 by 0.0240 and used an additional 1,042.8 seconds, bringing combined E05 and E06 training time to 1,988.9 seconds. The team will report held-out test metrics and same-device latency separately. [Benchmark protocol](../docs/BENCHMARK_PROTOCOL.md)
