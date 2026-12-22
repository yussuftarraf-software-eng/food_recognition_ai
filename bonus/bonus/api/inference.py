"""Model loading and preprocessing shared by the API, webcam client and quantization notebook.
The preprocessing and freezing logic must stay identical to notebooks/shared_utils.ipynb."""
import json
from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
CLASS_NAMES = json.loads((ROOT / "data" / "class_names.json").read_text())
IMG_SIZE = 224
DEFAULT_MODEL = "EfficientNetB0"

BACKBONES = {
    "EfficientNetB0": (keras.applications.EfficientNetB0, keras.applications.efficientnet.preprocess_input),
    "DenseNet121": (keras.applications.DenseNet121, keras.applications.densenet.preprocess_input),
    "MobileNetV2": (keras.applications.MobileNetV2, keras.applications.mobilenet_v2.preprocess_input),
    "ResNet50": (keras.applications.ResNet50, keras.applications.resnet50.preprocess_input),
    "ConvNeXtTiny": (keras.applications.ConvNeXtTiny, keras.applications.convnext.preprocess_input),
}


def model_file(name):
    for suffix in ("_ft.keras", "_ft.weights.h5"):
        path = MODELS_DIR / (name + suffix)
        if path.exists():
            return path
    return None


def available_models():
    return [n for n in BACKBONES if model_file(n)]


def load_model(name):
    path = model_file(name)
    if path is None:
        raise FileNotFoundError(f"No saved model for {name} in {MODELS_DIR}")
    if not path.name.endswith(".weights.h5"):
        return keras.models.load_model(path, compile=False)

    # Weights only: rebuild the same network, with the same layers unfrozen as during
    # fine-tuning (the order of the weights in the file depends on it).
    base = BACKBONES[name][0](include_top=False, weights=None, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.4, name="head_dropout")(x)
    out = layers.Dense(len(CLASS_NAMES), activation="softmax", name="predictions")(x)
    model = keras.Model(inputs, out, name=name.lower())
    n = max(1, int(len(base.layers) * 0.05))
    base.trainable = True
    for layer in base.layers[:-n]:
        layer.trainable = False
    for layer in base.layers[-n:]:
        layer.trainable = not isinstance(layer, layers.BatchNormalization)
    model.load_weights(str(path))
    return model


def preprocess(bgr, name):
    """OpenCV BGR uint8 image -> model input batch of one (center crop, resize, CLAHE, scaling)."""
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    img = cv2.resize(img[top:top + s, left:left + s], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return BACKBONES[name][1](img[None].astype(np.float32))


def top3(model, name, bgr):
    probs = model.predict_on_batch(preprocess(bgr, name))[0]
    return [{"class": CLASS_NAMES[i], "confidence": float(probs[i])} for i in np.argsort(probs)[::-1][:3]]
