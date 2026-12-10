# Google Colab setup

1. Extract the outer submission ZIP. Upload the resulting `Clothing_CNN` folder to `My Drive/ClothingCNN/`. Leave `all models/model_repository.zip` compressed. The source file `My Drive/ClothingCNN/Clothing_CNN/src/shared_data.py` should now exist.
2. Open a notebook from the [index](../notebooks/README.md) in a fresh Colab runtime. Choose a GPU for training and comparable latency measurements. Grant Drive access when prompted. To use another location, change `DRIVE` and `SOURCE` in the setup cell.
3. Setup copies the code, tests, split files and configurations into a new runtime directory. Evaluation and benchmark notebooks prepare the submitted weights there. No Git branch or personal archive is required. If a dependency is missing, install the packages from `requirements.txt` and restart the runtime.
4. For a quick check, run Eda Özbey’s setup notebook. It verifies the weights and classifies a validation batch. To inspect the submitted results without computation, open the [result tables](../reports/README.md).
5. Training creates new runs. In Ali Eren Uysal’s training notebook, leave `SELECTED` empty for smoke tests. To train, set `RUN_SMOKE = False` and choose IDs such as `SELECTED = {"E02"}`. Run E05 before E06. The other fine-tuning pairs are E03 → E04 and E07 → E08.

New evaluation outputs are stored under `MyDrive/ClothingCNN/reproductions/<session>` and benchmark exports under `MyDrive/ClothingCNN/benchmark/<session>`. Download Ömer Burak Çakar’s exported ZIPs before closing the runtime. Saved historical notebook outputs may show the original runtime directories.
