# Project progress | 5 December 2026

## Integrated work

The shared implementation on GitHub includes Member 1's data pipeline through PR #1 (merge `56c1b15`, implementation `49c493e`) and Member 2's training and benchmark infrastructure through PR #2 (implementation `24c81e0`).

| Area | Evidence available in the repository | Remaining work |
|---|---|---|
| Shared Fashion-MNIST data | Seed 42 stratified split, saved indices, class counts, exact-pixel leakage report and model-specific preprocessing | Use the same publication in every official run |
| Member 1 models | Preprocessing for Standard CNN and MobileNetV2 | Implement and train E01, E03, E04 and the Standard CNN controls |
| Member 2 models | Separable CNN and EfficientNetB0 factories, validation Macro-F1 selection, distinct checkpoints, experiment configs and Colab workflows | All five official runs completed; share selected checkpoints and compare with the other members |
| Member 3 evaluation | Shared class order and checkpoint handoff documented | ResNet50 E07/E08, final evaluation, robustness analysis and Streamlit demo |
| Efficiency comparison | Benchmark CLI, notebook, tests and eight-entry registry | Register approved checkpoints and measure them together |

## What has been verified

- The shared-data acceptance tests reproduced both index arrays and all six exact-pixel duplicate and overlap counts. Each class has 5,000 training, 1,000 validation and 1,000 test examples. Near-duplicates remain outside this check. [Published leakage report](../splits/leakage_report.json)
- Both Member 2 models produced ten probabilities per image on real batches. The EfficientNet input check used random initialization. The local test suite passed all 30 tests.
- The [executed Colab lab](../notebooks/01_member2_lab.ipynb) records a passing E02 unit test, normalized softmax output and 7,283 parameters for both E02 and A04. Training-mode dropout masked activations and inference preserved the ten input ones.
- The five official training records are now available. Each selected model matched the SHA-256 in its metadata, and E06 names the completed E05 run as its parent. [Official validation results](../reports/README.md)

## Next deliverables

Member 1 can use E02 as the matched comparison for E01. Member 3 can verify E02/E05/E06 on validation data before the team locks the final test protocol. Member 2 will run the common benchmark once the team registers its approved checkpoints. The [team handoff](TEAM_HANDOFF.md) lists run IDs and artifact locations.
