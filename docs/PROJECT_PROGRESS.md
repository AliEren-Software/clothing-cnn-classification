
# Project Progress | 6 December 2026

## Integrated Work

The repository includes Member 1's Fashion-MNIST data pipeline (PR #1), Member 2's training and benchmark infrastructure (PR #2 and PR #5), and Member 1's Standard CNN and MobileNetV2 experiments (PR #4).

| Area | Completed Work | Remaining Work |
|---|---|---|
| Shared Fashion-MNIST data | Stratified 50k/10k/10k split, seed 42, saved indices, duplicate/leakage checks, model-specific preprocessing and augmentation | Maintain consistent split and preprocessing across all official experiments |
| Member 1 models | E01 Standard CNN, E03 MobileNetV2 Frozen, E04 MobileNetV2 Fine-tuning: training, test evaluation, checkpoints and result archives completed | Support final comparisons, benchmark and report |
| Member 2 models | E02 Separable CNN, E05 EfficientNetB0 Frozen, E06 Fine-tuning, A03 Depth Ablation and A04 Dropout Ablation completed | Finalize common efficiency benchmark and comparison |
| Member 3 evaluation | Responsibilities assigned for ResNet50, robustness, common evaluation and demo | Verify completion and integrate results |
| Efficiency comparison | Benchmark infrastructure and test coverage available | Run matched-model comparison with approved checkpoints on the same device |

## Member 1 — Official Experiment Results

| Experiment | Best Epoch | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|
| E01 — Standard CNN | 15 | 0.8093 | 81.02% | 0.8036 |
| E03 — MobileNetV2 Frozen | 4 | 0.8839 | 87.53% | 0.8764 |
| E04 — MobileNetV2 Fine-tuning | 10 | 0.9165 | 90.33% | 0.9030 |

E01 was trained from scratch. E03 used an ImageNet-pretrained MobileNetV2 with a frozen backbone. E04 started from the best E03 checkpoint and fine-tuned selected final convolutional layers while keeping BatchNormalization layers frozen.

The three selected checkpoints, training records, test reports and confusion matrices were shared with the team.

## Member 2 — Official Validation Results

| Experiment | Validation Macro-F1 |
|---|---:|
| E02 — Separable CNN | 0.7231 |
| E05 — EfficientNetB0 Frozen | 0.8922 |
| E06 — EfficientNetB0 Fine-tuning | 0.9162 |
| A03 — Depth Ablation | 0.8237 |
| A04 — Dropout Ablation | 0.7439 |

These values are validation results and are not directly equivalent to Member 1's held-out test results.

## Verified Checks

- The shared Fashion-MNIST split contains 50,000 training, 10,000 validation and 10,000 official test images.
- Seed 42 is used for the shared split.
- Member 1's E01, E03 and E04 official training runs and held-out test evaluations are complete.
- Member 1's selected checkpoints and experiment artifacts have been delivered.
- The existing repository test suite passed all 30 tests on the updated main branch.
- MobileNetV2 uses 96x96x3 images normalized to [-1,1].
- E04 was initialized from the best E03 checkpoint.

## Next Deliverables

1. Complete and verify the common inference-latency benchmark on the same device.
2. Confirm Member 3's E07/E08, robustness, and demo results.
3. Consolidate official test results and cross-model comparisons.
4. Complete the final project report and presentation.

See [results and figures](../reports/README.md), [team handoff](TEAM_HANDOFF.md), and [team contributions](../CONTRIBUTIONS.md).
