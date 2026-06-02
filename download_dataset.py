"""
download_dataset.py
-------------------
Downloads a pothole classification dataset and organises it into:
  dataset/
    train/pothole/   train/normal/
    val/pothole/     val/normal/
    test/pothole/    test/normal/

Two download strategies are attempted in order:
  1. Roboflow public export (no API key needed)
  2. Fallback: auto-generate a tiny synthetic dataset so the rest of
     the pipeline can be tested without internet access.

Usage:
    python download_dataset.py
"""

import os
import zipfile
import shutil
import random
import requests
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_DIR = Path("dataset")

# Roboflow public classification export — pothole vs normal
ROBOFLOW_URL = (
    "https://universe.roboflow.com/ds/pothole-classification-v1/download/folder"
)

SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
CLASSES = ["pothole", "normal"]
IMG_SIZE = (224, 224)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_dirs():
    for split in SPLITS:
        for cls in CLASSES:
            (DATASET_DIR / split / cls).mkdir(parents=True, exist_ok=True)


def _split_and_copy(src_dir: Path, class_name: str):
    """Copy images from a flat source folder into split sub-dirs."""
    images = list(src_dir.glob("*.jpg")) + list(src_dir.glob("*.png")) + \
             list(src_dir.glob("*.jpeg"))
    random.shuffle(images)
    n = len(images)
    boundaries = {
        "train": int(n * SPLITS["train"]),
        "val":   int(n * (SPLITS["train"] + SPLITS["val"])),
    }
    for i, img in enumerate(images):
        if i < boundaries["train"]:
            split = "train"
        elif i < boundaries["val"]:
            split = "val"
        else:
            split = "test"
        shutil.copy2(img, DATASET_DIR / split / class_name / img.name)


# ── Strategy 1 : Roboflow ─────────────────────────────────────────────────────

def download_roboflow() -> bool:
    """Try to download from Roboflow universe public dataset."""
    try:
        # Primary: use roboflow SDK if installed
        from roboflow import Roboflow  # type: ignore
        rf = Roboflow(api_key="")  # public project needs no key for some exports
        project = rf.workspace("pothole-detection-k5aim").project("pothole-detection-owxfr")
        dataset = project.version(1).download("folder", location=str(DATASET_DIR / "_rf"))
        _reorganise_roboflow(Path(dataset.location))
        return True
    except Exception:
        pass

    # Secondary: direct zip download
    try:
        zip_path = Path("_rf_dataset.zip")
        print("[download] Fetching Roboflow dataset …")
        with requests.get(ROBOFLOW_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(zip_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
                for chunk in r.iter_content(8192):
                    f.write(chunk)
                    bar.update(len(chunk))
        _extract_zip(zip_path)
        return True
    except Exception as e:
        print(f"[warn] Roboflow download failed: {e}")
        return False


def _extract_zip(zip_path: Path):
    tmp = Path("_rf_tmp")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(tmp)
    _reorganise_roboflow(tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    zip_path.unlink(missing_ok=True)


def _reorganise_roboflow(root: Path):
    """
    Roboflow folder-format exports look like:
      root/train/pothole/*.jpg   root/train/normal/*.jpg
      root/valid/pothole/*.jpg   …
    Map valid → val and copy everything under DATASET_DIR.
    """
    _make_dirs()
    split_map = {"train": "train", "valid": "val", "test": "test"}
    for src_split, dst_split in split_map.items():
        for cls in CLASSES:
            src = root / src_split / cls
            if not src.exists():
                continue
            for img in src.glob("*"):
                if img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    shutil.copy2(img, DATASET_DIR / dst_split / cls / img.name)
    if Path("_rf_tmp").exists():
        shutil.rmtree("_rf_tmp", ignore_errors=True)


# ── Strategy 2 : Kaggle ───────────────────────────────────────────────────────

def download_kaggle() -> bool:
    """Try kaggle API — requires ~/.kaggle/kaggle.json."""
    try:
        # Check credentials exist before importing kaggle (avoids interactive prompt)
        kaggle_token = Path.home() / ".kaggle" / "kaggle.json"
        kaggle_token2 = Path.home() / ".kaggle" / "access_token"
        if not kaggle_token.exists() and not kaggle_token2.exists():
            print("[warn] Kaggle credentials not found, skipping.")
            return False
        import kaggle  # type: ignore
        print("[download] Fetching dataset via Kaggle API …")
        kaggle.api.dataset_download_files(
            "sovitrath/roadpotholes",
            path="_kaggle_tmp",
            unzip=True,
        )
        _reorganise_kaggle(Path("_kaggle_tmp"))
        return True
    except Exception as e:
        print(f"[warn] Kaggle download failed: {e}")
        return False


def _reorganise_kaggle(root: Path):
    _make_dirs()
    # Expected layout: root/Pothole/*.jpg  root/Normal/*.jpg
    folder_map = {
        "Pothole": "pothole", "pothole": "pothole",
        "Normal": "normal",   "normal": "normal",
        "No Pothole": "normal",
    }
    for src_name, cls in folder_map.items():
        src = root / src_name
        if src.exists():
            _split_and_copy(src, cls)
    shutil.rmtree(root, ignore_errors=True)


# ── Strategy 3 : Synthetic fallback ──────────────────────────────────────────

def _make_synthetic():
    """
    Generate 400 tiny synthetic images so the pipeline works offline.
    Pothole images = dark circular blob on grey road texture.
    Normal images  = uniform grey road texture.
    """
    print("[info] Generating synthetic dataset for offline testing …")
    _make_dirs()
    rng = np.random.default_rng(42)

    def _road(size=224):
        img = rng.integers(100, 160, (size, size, 3), dtype=np.uint8)
        return img

    def _pothole(size=224):
        img = _road(size)
        cx, cy = rng.integers(40, size - 40, 2)
        rx, ry = rng.integers(20, 50, 2)
        Y, X = np.ogrid[:size, :size]
        mask = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1
        img[mask] = rng.integers(20, 60, 3)
        return img

    counts = {"train": 200, "val": 60, "test": 40}
    for split, n in counts.items():
        for i in range(n // 2):
            Image.fromarray(_pothole()).save(
                DATASET_DIR / split / "pothole" / f"syn_{i:04d}.jpg")
            Image.fromarray(_road()).save(
                DATASET_DIR / split / "normal" / f"syn_{i:04d}.jpg")
    print("[info] Synthetic dataset created.")


# ── Summary ───────────────────────────────────────────────────────────────────

def _print_summary():
    print("\n── Dataset Summary ──────────────────────────────────────")
    for split in ["train", "val", "test"]:
        for cls in CLASSES:
            p = DATASET_DIR / split / cls
            n = len(list(p.glob("*"))) if p.exists() else 0
            print(f"  {split:5s}/{cls:8s}: {n:4d} images")
    print("─────────────────────────────────────────────────────────\n")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if (DATASET_DIR / "train" / "pothole").exists() and \
       any((DATASET_DIR / "train" / "pothole").iterdir()):
        print("[skip] Dataset already present.")
    else:
        ok = download_roboflow() or download_kaggle()
        if not ok:
            _make_synthetic()
    _print_summary()
