# Project report and experiment evidence

The [final project report (PDF)](Fashion_MNIST_Project_Report.pdf) covers the Fashion-MNIST dataset and splits, CNN architectures, training and fine-tuning, held-out results, error analysis, robustness, and the Streamlit demo. The appendices provide per-class precision and recall for all ten experiments, along with run IDs and checkpoint hash prefixes.

## Experiment records

The experiment links open per-class precision, recall and F1. Epochs show the selected epoch and the total number run. Time covers the individual training stage in seconds. Fine-tuning time excludes its frozen parent.

| ID | Model | Parameters | Epochs | Seconds | Figures |
|---|---|---:|---:|---:|---|
| [E01](evaluation/test/E01/classification_report.txt) | Standard CNN | 23,626 | 15 / 15 | 172.9 | [Curves](../runs/E01/20261205T102821Z-2f22ff19baad/training_curves.png) · [Confusion matrix](evaluation/test/E01/confusion_matrix.png) · [Errors](evaluation/test/E01/errors.png) |
| [E02](evaluation/test/E02/classification_report.txt) | Separable CNN | 7,283 | 14 / 15 | 183.7 | [Curves](../runs/E02/20261205T100426Z-51b9e698061b/training_curves.png) · [Confusion matrix](evaluation/test/E02/confusion_matrix.png) · [Errors](evaluation/test/E02/errors.png) |
| [E03](evaluation/test/E03/classification_report.txt) | MobileNetV2 · frozen | 2,270,794 | 4 / 7 | 601.9 | [Curves](../runs/E03/20261205T113601Z-335d20ec66d2/training_curves.png) · [Confusion matrix](evaluation/test/E03/confusion_matrix.png) · [Errors](evaluation/test/E03/errors.png) |
| [E04](evaluation/test/E04/classification_report.txt) | MobileNetV2 · fine-tuned | 2,270,794 | 10 / 10 | 970.6 | [Curves](../runs/E04/20261205T115055Z-a2a5920c2619/training_curves.png) · [Confusion matrix](evaluation/test/E04/confusion_matrix.png) · [Errors](evaluation/test/E04/errors.png) |
| [E05](evaluation/test/E05/classification_report.txt) | EfficientNetB0 · frozen | 4,062,381 | 8 / 11 | 946.0 | [Curves](../runs/E05/20261205T101326Z-9eeb7337bb50/training_curves.png) · [Confusion matrix](evaluation/test/E05/confusion_matrix.png) · [Errors](evaluation/test/E05/errors.png) |
| [E06](evaluation/test/E06/classification_report.txt) | EfficientNetB0 · fine-tuned | 4,062,381 | 9 / 10 | 1042.8 | [Curves](../runs/E06/20261205T103253Z-0ad76008ed96/training_curves.png) · [Confusion matrix](evaluation/test/E06/confusion_matrix.png) · [Errors](evaluation/test/E06/errors.png) |
| [E07](evaluation/test/E07/classification_report.txt) | ResNet50 · frozen | 23,608,202 | 3 / 6 | 704.7 | [Curves](../runs/E07/20261209T182210Z-67a91b56526f/training_curves.png) · [Confusion matrix](evaluation/test/E07/confusion_matrix.png) · [Errors](evaluation/test/E07/errors.png) |
| [E08](evaluation/test/E08/classification_report.txt) | ResNet50 · fine-tuned | 23,608,202 | 10 / 10 | 1277.1 | [Curves](../runs/E08/20261209T184248Z-87e5a81b335a/training_curves.png) · [Confusion matrix](evaluation/test/E08/confusion_matrix.png) · [Errors](evaluation/test/E08/errors.png) |
| [A03](evaluation/test/A03/classification_report.txt) | Separable CNN · third block | 20,275 | 15 / 15 | 205.0 | [Curves](../runs/A03/20261205T112222Z-fe0d4417921e/training_curves.png) · [Confusion matrix](evaluation/test/A03/confusion_matrix.png) · [Errors](evaluation/test/A03/errors.png) |
| [A04](evaluation/test/A04/classification_report.txt) | Separable CNN · no dropout | 7,283 | 11 / 14 | 160.1 | [Curves](../runs/A04/20261205T112849Z-41e83f6d27f7/training_curves.png) · [Confusion matrix](evaluation/test/A04/confusion_matrix.png) · [Errors](evaluation/test/A04/errors.png) |

## Supporting files

- [Examples](figures/fashion_mnist_samples.png), [class distribution](figures/class_distribution.png) and [training augmentation](figures/augmentation_samples.png) document the inputs.
- [Validation](evaluation/validation/results.csv) and [test](evaluation/test/results.csv) use the same ten checkpoints. Each experiment folder includes raw and normalized confusion matrices, correct and incorrect examples, and `predictions.npz` with labels and ten-class scores.
- [Class-level F1](evaluation/test/per_class_f1.png) and [frequent confusions](evaluation/test/top_confusions.csv) show which classes drive the differences.
- [Robustness curves](robustness/test/robustness_curves.png) summarize [per-condition results](robustness/test/robustness_results.csv). [Corruption examples](robustness/test/corruption_examples.png) illustrate noise and translation.
- [Benchmark results](benchmark/benchmark_results.csv) include latency distributions, checkpoint size, parameter counts and run IDs. See the [protocol](../docs/BENCHMARK_PROTOCOL.md).
- [Training records](../runs) retain the run IDs, histories, configurations and checkpoint hashes. Author names and paths were standardized for distribution. The MobileNetV2 metadata uses Ömer Burak Çakar’s corrected records. The original training metrics and checkpoint bytes are unchanged.
