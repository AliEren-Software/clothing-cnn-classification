# Individual contributions

## Ömer Burak Çakar

Prepared Fashion-MNIST, produced the stratified split, checked data leakage and implemented the preprocessing and augmentation pipeline. Trained the Standard CNN (E01) and frozen and fine-tuned MobileNetV2 (E03 and E04). Supplied independent test reports for these three models.

[Notebook](notebooks/Omer_Burak_Cakar/01_Standard_CNN_and_MobileNetV2.ipynb) · [Data loader](src/data_loader.py) · [Preprocessing](src/preprocessing.py) · [Standard CNN](src/standard_cnn.py) · [MobileNetV2](src/mobilenet_v2.py)

## Ali Eren Uysal

Organized the repository and Colab workflow, implemented the shared data adapter and training pipeline, and trained the Separable CNN (E02) and EfficientNetB0 (E05 and E06). Tested depth (A03) and dropout (A04) separately. Measured the size and inference latency of all eight main models on one Tesla T4.

[Notebooks](notebooks/Ali_Eren_Uysal) · [Data adapter](src/shared_data.py) · [Training](src/training.py) · [Separable CNN](src/separable_cnn.py) · [EfficientNetB0](src/efficientnet_b0.py) · [Benchmark](src/benchmark.py)

## Eda Özbey

Implemented and trained frozen and fine-tuned ResNet50 (E07 and E08). Evaluated the ten selected checkpoints, analyzed classification errors and robustness, built the Streamlit app and assembled the final report.

[Notebooks](notebooks/Eda_Ozbey) · [ResNet50](src/resnet50.py) · [Evaluation](src/evaluate.py) · [Robustness](src/robustness.py) · [Demo](demo/demo.py) · [Analysis](reports/Eda_Ozbey_Error_Analysis_and_Robustness.pdf)
