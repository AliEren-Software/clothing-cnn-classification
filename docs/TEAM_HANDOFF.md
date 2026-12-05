# Team handoff

## Shared inputs received from Member 1

Member 1 published the split and preprocessing in commit `49c493e`. Member 2 reproduced both index arrays, checked the exact-pixel leakage report, and ran both model families on real batches. The validation and test batches matched Member 1's preprocessing and label order. The [data contract](DATA_CONTRACT.md) records the accepted shapes, scales and augmentation.

## Member 1 and Member 2: matched scratch models

Before interpreting E01 against E02, confirm matching split hashes, seed, optimizer, training budget, pooling, classifier head and dropout. E02 uses two blocks with 32 and 64 filters, global average pooling, a 64-unit dense layer and dropout 0.3. Exchange run IDs, configuration files and validation summaries. Member 1 supplies approved E01/E03/E04 checkpoint records for the benchmark.

## Member 2 and Member 3: model delivery

When E02 finishes, give Member 3 read access to the selected checkpoint and its metadata. Check that the model loads and produces ten scores per image in the shared class order on validation data. Repeat for E05 and E06. Keep the E05 parent run ID with E06. Each artifact root contains `checkpoints/<experiment>/<run-id>.keras` and `runs/<experiment>/<run-id>/metadata.json`.

| Member 2 checkpoint | Recipient | Official run ID and artifact location |
|---|---|---|
| E02 | Members 1 and 3 | Pending |
| E05 | Member 3 | Pending |
| E06 | Member 3 | Pending |

Member 3 supplies approved E07/E08 records. After model selection is locked, Member 3 evaluates the selected checkpoints on the official test set. Member 2 measures E01-E08 on the same device following the [benchmark protocol](BENCHMARK_PROTOCOL.md). Report A03 and A04 separately against E02.
