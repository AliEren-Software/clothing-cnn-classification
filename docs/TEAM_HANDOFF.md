# Team handoff

## Shared inputs received from Member 1

Member 1 published the split and preprocessing in commit `49c493e`. Member 2 reproduced both index arrays, checked the exact-pixel leakage report, and ran both model families on real batches. The validation and test batches matched Member 1's preprocessing and label order. The [data contract](DATA_CONTRACT.md) records the accepted shapes, scales and augmentation.

## Member 1 and Member 2: matched scratch models

Before interpreting E01 against E02, confirm matching split hashes, seed, optimizer, training budget, pooling, classifier head and dropout. E02 uses two blocks with 32 and 64 filters, global average pooling, a 64-unit dense layer and dropout 0.3. Exchange run IDs, configuration files and validation summaries. Member 1 supplies approved E01/E03/E04 checkpoint records for the benchmark.

## Member 2 and Member 3: model delivery

Member 2 completed the three main runs below. To access the model binaries, request read access to `ClothingCNN/member2/` on the training Drive. Use that folder as the artifact root. A local project checkout containing the copied checkpoints and runs has the same layout. Git excludes the model binaries. Use the checkpoint path and SHA-256 recorded in each metadata file to verify the copy, then load the model and check class order on validation data.

| Experiment | Recipient | Run ID and metadata | Checkpoint relative to artifact root |
|---|---|---|---|
| E02 | Members 1 and 3 | [20261205T100426Z-51b9e698061b](../runs/E02/20261205T100426Z-51b9e698061b/metadata.json) | `checkpoints/E02/20261205T100426Z-51b9e698061b.keras` |
| E05 | Member 3 | [20261205T101326Z-9eeb7337bb50](../runs/E05/20261205T101326Z-9eeb7337bb50/metadata.json) | `checkpoints/E05/20261205T101326Z-9eeb7337bb50.keras` |
| E06 | Member 3 | [20261205T103253Z-0ad76008ed96](../runs/E06/20261205T103253Z-0ad76008ed96/metadata.json) | `checkpoints/E06/20261205T103253Z-0ad76008ed96.keras` |

Member 3 supplies approved E07/E08 records. After model selection is locked, Member 3 evaluates the selected checkpoints on the official test set. Member 2 measures E01-E08 on the same device following the [benchmark protocol](BENCHMARK_PROTOCOL.md). Report A03 and A04 separately against E02.
