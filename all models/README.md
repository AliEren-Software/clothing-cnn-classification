# all models

Put the team's model archive here, for example `ClothingCNN-20261209T213211Z-1-001.zip`.

The demo (`streamlit run demo/demo.py`) extracts the trained checkpoints from it on its first start. You can also run `python -m scripts.prepare_models` yourself.

The ZIP file and everything extracted from it stay on your computer: Git ignores this folder except for this README, because the archive is larger than GitHub's 100 MB file limit.

To use a new archive, replace the ZIP file and delete `registry.json` and the `extracted` folder here.
