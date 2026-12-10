# Trained models

The academic submission includes `model_repository.zip`. If you cloned the repository, download the archive from Release v1.0.0. Keep the ZIP in this folder and run `python -m scripts.prepare_models` from the project root. The demo also prepares models on first launch. [Download `model_repository.zip`](https://github.com/AliEren-Software/clothing-cnn-classification/releases/download/v1.0.0/model_repository.zip)

| Architecture folder | Experiments |
|---|---|
| `standard_cnn` | E01 from scratch |
| `separable_cnn` | E02 baseline, A03 third block, A04 zero dropout |
| `mobilenet_v2` | E03 frozen, E04 fine-tuned |
| `efficientnet_b0` | E05 frozen, E06 fine-tuned |
| `resnet50` | E07 frozen, E08 fine-tuned |

Each architecture contains `checkpoints/<ID>/<run-id>.keras` and `runs/<ID>/<run-id>/metadata.json`. Preparation verifies the SHA-256 digest of each checkpoint and creates `registry.json`. Existing extracted models are reused. Move an older extracted folder and its registry aside before changing archives. See the [experiment index](../reports/README.md) for training histories and results.
