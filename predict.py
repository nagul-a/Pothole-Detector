"""
predict.py
----------
Inference helper — loads the trained CNN and classifies a single image.

Usage (standalone):
    python predict.py path/to/image.jpg
"""

import sys
import numpy as np
import cv2
from pathlib import Path
import tensorflow as tf

IMG_SIZE   = (224, 224)
MODEL_PATH = Path("models/pothole_cnn.keras")
CLASSES    = ["Normal", "Pothole"]   # index 0=normal, 1=pothole

# ── Load model once at import time (avoids repeated disk reads) ───────────────
_model: tf.keras.Model | None = None

def _load_model() -> tf.keras.Model:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. "
                "Run train.py first."
            )
        _model = tf.keras.models.load_model(str(MODEL_PATH))
    return _model


# ── Public API ────────────────────────────────────────────────────────────────

def preprocess(image_path: str) -> np.ndarray:
    """Read and preprocess an image file → (1, 224, 224, 3) float32 array."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)


def predict(image_path: str) -> dict:
    """
    Run inference on a single image.

    Returns:
        {
          "label":      "Pothole" | "Normal",
          "confidence": float (0-100),
          "pothole":    bool,
          "raw_score":  float (sigmoid output)
        }
    """
    model  = _load_model()
    tensor = preprocess(image_path)
    score  = float(model.predict(tensor, verbose=0)[0][0])
    pothole = score >= 0.5
    label   = "Pothole" if pothole else "Normal"
    confidence = score * 100 if pothole else (1 - score) * 100

    return {
        "label":      label,
        "confidence": round(confidence, 2),
        "pothole":    pothole,
        "raw_score":  round(score, 4),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    result = predict(sys.argv[1])
    print(f"\nPrediction : {result['label']}")
    print(f"Confidence : {result['confidence']:.1f}%")
    print(f"Raw score  : {result['raw_score']}")
