# Shared Fashion-MNIST data contract

Ömer Burak Çakar published the shared data at commit 49c493e. Use the repository's `splits/split_manifest.json`, `train_indices.npy`, `val_indices.npy` and `leakage_report.json` in the splits directory. The adapter verifies the reviewed manifest (SHA-256 with LF line endings) and the exact binary index digests. Use the same manifest identifier in benchmark metadata across platforms.

Indices are one-dimensional integers into the original 60,000 Keras training examples. Train and validation partition these indices exactly once, with 5,000 and 1,000 examples of each class respectively. The test split is the original 10,000 examples in official order, with 1,000 per class. The adapter checks indices against the original labels. Class order is T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

## Dataset interface

Call `src.shared_data.get_datasets(model_name, batch_size=64, seed=42)`. The adapter loads raw images with Ömer Burak Çakar's loader, applies the published indices, and calls Ömer Burak Çakar's `preprocess_images` on individual batches. Only training batches are shuffled and passed to `build_training_augmentation()`. Validation and test retain the source order and include the final partial batch.

| Model | Sample shape | Pixel values |
|---|---|---|
| standard_cnn, separable_cnn | 28 × 28 × 1 | float32 in [0, 1] |
| mobilenet_v2 | 96 × 96 × 3 | float32 in [-1, 1] |
| resnet50 | 96 × 96 × 3 | float32 in [0, 255], internal Caffe preprocessing |
| efficientnet_b0 | 96 × 96 × 3 | float32 in [0, 255], identical grayscale channels |

Labels are sparse integers 0–9, one per image. For EfficientNet, resize each image or batch and replicate channels before the backbone's built-in rescaling. Training translation uses height and width factors of 0.1, bilinear interpolation and constant zero fill. Apply it once in the shared loader. Validation and test are deterministic. Cache only deterministic work when memory permits. Prefetch batched samples. The adapter records the reviewed pipeline revision with each official run. Review the manifest identity and update the adapter when a new split is published.

Synthetic smoke inputs are generated locally and carry a development identifier. Final experiments require the approved manifest and the shared loader.
