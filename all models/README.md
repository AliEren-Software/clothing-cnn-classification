# Model repository

`model_repository/` groups trained checkpoints and training records by architecture:

- `standard_cnn/`: E01
- `separable_cnn/`: E02, A03 and A04
- `mobilenet_v2/`: E03 and E04
- `efficientnet_b0/`: E05 and E06
- `resnet50/`: E07 and E08

Each architecture contains `checkpoints/` and `runs/` directories. `reports/` contains evaluation and robustness results; `supporting/` contains original archives and patches. The original delivery archives retain their original internal structure.

Place `model_repository.zip` in this folder. On first start the demo extracts it into `model_repository/`, verifies checkpoint SHA-256 checksums and creates `registry.json`. You can also run `python -m scripts.prepare_models`. Existing extracted folders are reused; to switch archives, move the existing folder and registry aside first. Model files are not tracked in Git.
