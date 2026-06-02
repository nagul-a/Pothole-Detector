"""
train.py
--------
Trains a custom CNN for binary classification: pothole vs normal.

Steps:
  1. Load dataset from dataset/ (run download_dataset.py first)
  2. Apply data augmentation
  3. Build and compile CNN
  4. Train with callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)
  5. Save model to models/pothole_cnn.keras
  6. Save training plots and evaluation metrics to training/

Usage:
    python train.py
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless — no display needed
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# ── Config ────────────────────────────────────────────────────────────────────
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS      = 30
LR          = 1e-3
DATASET_DIR = Path("dataset")
MODEL_DIR   = Path("models");  MODEL_DIR.mkdir(exist_ok=True)
TRAIN_DIR   = Path("training"); TRAIN_DIR.mkdir(exist_ok=True)
MODEL_PATH  = MODEL_DIR / "pothole_cnn.keras"
CLASSES     = ["normal", "pothole"]   # alphabetical → index 0=normal, 1=pothole

# ── 1. Data loaders ───────────────────────────────────────────────────────────

def make_dataset(split: str, augment: bool) -> tf.data.Dataset:
    """Return a tf.data.Dataset for the given split."""
    path = str(DATASET_DIR / split)

    ds = tf.keras.utils.image_dataset_from_directory(
        path,
        labels="inferred",
        label_mode="binary",
        class_names=CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=(split == "train"),
        seed=42,
    )

    AUTOTUNE = tf.data.AUTOTUNE

    def preprocess(x, y):
        x = tf.cast(x, tf.float32) / 255.0
        return x, y

    augmentor = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomBrightness(0.15),
        layers.RandomContrast(0.15),
    ])

    ds = ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    if augment:
        ds = ds.map(lambda x, y: (augmentor(x, training=True), y),
                    num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


# ── 2. Model ──────────────────────────────────────────────────────────────────

def build_model() -> models.Model:
    """Custom CNN: Conv→BN→Pool blocks + Dense head."""
    inp = layers.Input(shape=(*IMG_SIZE, 3))

    x = _conv_block(inp,  32, 3)
    x = _conv_block(x,    64, 3)
    x = _conv_block(x,   128, 3)
    x = _conv_block(x,   256, 3)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inp, out, name="PotholeCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    return model


def _conv_block(x, filters: int, kernel: int):
    x = layers.Conv2D(filters, kernel, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters, kernel, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.2)(x)
    return x


# ── 3. Train ──────────────────────────────────────────────────────────────────

def train():
    print("[train] Loading datasets …")
    train_ds = make_dataset("train", augment=True)
    val_ds   = make_dataset("val",   augment=False)
    test_ds  = make_dataset("test",  augment=False)

    model = build_model()
    model.summary()

    cbs = [
        callbacks.ModelCheckpoint(str(MODEL_PATH), save_best_only=True,
                                  monitor="val_accuracy", verbose=1),
        callbacks.EarlyStopping(patience=7, restore_best_weights=True,
                                monitor="val_accuracy", verbose=1),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=3,
                                    monitor="val_loss", verbose=1),
    ]

    print("[train] Starting training …")
    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=EPOCHS, callbacks=cbs)

    # ── 4. Plots ─────────────────────────────────────────────────────────────
    _plot_history(history)

    # ── 5. Evaluate ──────────────────────────────────────────────────────────
    print("\n[eval] Evaluating on test set …")
    loss, acc, prec, rec = model.evaluate(test_ds, verbose=0)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    metrics = {"accuracy": round(acc, 4), "precision": round(prec, 4),
               "recall": round(rec, 4), "f1_score": round(f1, 4),
               "loss": round(loss, 4)}
    print(json.dumps(metrics, indent=2))

    # Save metrics for the web app
    with open(TRAIN_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f)

    # ── 6. Confusion matrix ──────────────────────────────────────────────────
    _confusion(model, test_ds)

    print(f"\n[done] Model saved → {MODEL_PATH}")
    return metrics


# ── Helpers ───────────────────────────────────────────────────────────────────

def _plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, metric, title in zip(axes,
                                  [("accuracy", "val_accuracy"),
                                   ("loss",     "val_loss")],
                                  ["Accuracy", "Loss"]):
        ax.plot(history.history[metric[0]],  label=f"Train {title}")
        ax.plot(history.history[metric[1]],  label=f"Val {title}")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(TRAIN_DIR / "training_curves.png", dpi=120)
    plt.close()
    print(f"[plot] Training curves → {TRAIN_DIR}/training_curves.png")


def _confusion(model, test_ds):
    y_true, y_pred = [], []
    for x, y in test_ds:
        preds = model.predict(x, verbose=0)
        y_pred.extend((preds > 0.5).astype(int).flatten().tolist())
        y_true.extend(y.numpy().astype(int).flatten().tolist())

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred,
                                   target_names=CLASSES, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=CLASSES))

    # Save classification report
    with open(TRAIN_DIR / "classification_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # Plot confusion matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(TRAIN_DIR / "confusion_matrix.png", dpi=120)
    plt.close()
    print(f"[plot] Confusion matrix → {TRAIN_DIR}/confusion_matrix.png")


# ── Entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Limit GPU memory growth
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    train()
