# Food Recognition (20 classes)

Basic of AI Skills team project, Computer Vision track. The goal is to recognize a dish from a photo using transfer learning and fine-tuning, and to compare several CNN architectures.

## Overview

- **Dataset:** `food20`, 20 food classes with 1000 JPG images each. Source: _add the dataset source_
- **Split:** 70% train, 15% validation, 15% test, stratified, seed 42
- **Preprocessing:** center crop, resize to 224×224, CLAHE (OpenCV), model-specific scaling. Augmentation is used on training data only
- **Baselines** (trained from scratch, Adam, learning rate 0.001, batch size 64, up to 30 epochs, early stopping):
  - MLP: images downsampled to 64×64, two dense layers (512 and 256) with dropout
  - Custom CNN: four convolution blocks, global average pooling and dropout (about 395K parameters)
- **Transfer learning:** MobileNetV2, DenseNet121, EfficientNetB0, ResNet50, ConvNeXt-Tiny (feature extraction, then fine-tuning)

## Results (test set)

| Model | Accuracy | Macro F1 | Parameters | Training | Inference per image |
|---|---|---|---|---|---|
| EfficientNetB0 | 75.8% | 0.759 | 4.08M | 14.8 min | 1.86 ms |
| DenseNet121 | 71.2% | 0.712 | 7.06M | 16.3 min | 1.89 ms |
| MobileNetV2 | 70.1% | 0.701 | 2.28M | 13.0 min | 1.29 ms |
| Custom CNN (baseline) | 27.9% | 0.260 | 0.39M | 2.9 min | 1.14 ms |
| MLP (baseline) | 11.5% | 0.058 | 6.43M | 9.2 min | 1.19 ms |

Transfer learning gives a large gain: EfficientNetB0 is about 48 points more accurate than the custom CNN. The MLP is barely above random guessing (5%).

ResNet50 and ConvNeXt-Tiny results are pending. MobileNetV2 is due for a rerun with the current loss function.

## Project structure

```
Food_Recognition/
├── api/          inference.py, app.py, frontend.py, realtime.py
├── data/         class_names.json, split.csv, dataset
├── models/       saved models and weights
├── notebooks/    shared_utils, baseline, one per model, quantization
└── docs/         results and figures
```

## Requirements

- Windows, Python 3.10 (64-bit)
- TensorFlow 2.10. A GPU is optional (CUDA 11.2 with cuDNN 8.1, or DirectML). Install only one of these GPU options
- VS Code or Jupyter

## Installation

Run the setup `.bat` file from the project folder, or install manually:

```
py -3.10 -m venv venv
venv\Scripts\activate
pip install "tensorflow==2.10.1" "numpy==1.23.5" pandas matplotlib scikit-learn "opencv-python==4.10.0.84" Pillow ipykernel
pip install fastapi uvicorn python-multipart requests "streamlit==1.19.0" "altair<5" "protobuf==3.19.6"
```

If the setup chose DirectML, skip the `tensorflow==2.10.1` package and keep what the setup installed.

## How to run

**Notebooks:** open them in `notebooks/` and run all cells. Start with `baseline.ipynb`, which also needs `shared_utils.ipynb`, then run each model notebook.

The commands below are run from the project folder with `venv` activated.

| Feature | Command |
|---|---|
| API (docs at http://127.0.0.1:8000/docs) | `uvicorn app:app --app-dir api` |
| Front end (API must be running) | `streamlit run api/frontend.py` |
| Webcam (`q` to quit) | `python api/realtime.py` |
| Quantization | run `notebooks/quantization.ipynb` |

## Team roles

| Member | Role |
|---|---|
| _Name_ | _Role_ |
