
# Team Contributions

| Member | Integrated Contribution | Remaining Responsibilities |
|---|---|---|
| 1 | Implemented the Fashion-MNIST data pipeline, preprocessing, Standard CNN (E01), MobileNetV2 Frozen (E03), and MobileNetV2 Fine-tuning (E04). Completed training, held-out test evaluation, and checkpoint delivery. PR #1 and PR #4. | Support the common benchmark, final report, and presentation. |
| 2 | Implemented Separable CNN (E02), EfficientNetB0 Frozen/Fine-tuning (E05/E06), shared training infrastructure, ablation experiments (A03/A04), benchmarking, and Colab workflows. Completed five official training runs. | Finalize common benchmark and cross-model comparisons. |
| 3 | Responsible for ResNet50 (E07/E08), shared evaluation, robustness analysis, error analysis, and Streamlit demo. | Complete and integrate assigned deliverables; verify status with Member 3. |

## Member 1 — Completed Experiments

| Experiment | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| E01 — Standard CNN | 81.02% | 0.8036 |
| E03 — MobileNetV2 Frozen | 87.53% | 0.8764 |
| E04 — MobileNetV2 Fine-tuning | 90.33% | 0.9030 |

Member 1 completed all three official training runs using the approved Fashion-MNIST split and seed 42. The best checkpoints were selected using validation Macro-F1.

Model checkpoints, metadata, training histories, classification reports, confusion matrices, and final result archives were shared with the team.

Implementation references:
- Data pipeline: `49c493e` (PR #1)
- CNN and MobileNetV2 integration: `bcb2468` (PR #4)
- Metadata corrections: `e93b569` (PR #4)

All 30 repository tests passed after integration.

All members contribute to the final report and presentation.

See [project progress](docs/PROJECT_PROGRESS.md) and [team handoff](docs/TEAM_HANDOFF.md).
