"""
train_local.py — End-to-end Pothole Detector (No cloud/AWS required)

Usage (VS Code terminal):
    pip install ultralytics requests
    python train_local.py
"""

import os
import zipfile
import shutil
import requests
import torch
import yaml
from pathlib import Path
from ultralytics import YOLO

# ─── CONFIG ───────────────────────────────────────────────────────────────────

# Public Roboflow export URL (YOLO format, no-auth direct zip).
# Replace this URL with your own Roboflow/Kaggle direct-download link if needed.
DATASET_URL = (
    "https://public.roboflow.com/ds/pothole-detection/1/download/yolov8"
    # Fallback: swap with any direct .zip URL hosting a YOLO-format dataset
)

DATASET_ZIP  = "dataset.zip"
DATASET_DIR  = Path("dataset")
EPOCHS       = 50
IMG_SIZE     = 640
BATCH        = 16
MODEL_BASE   = "yolov8n.pt"   # nano — swap to yolov8s/m/l/x for more accuracy

# ─── 1. DOWNLOAD ──────────────────────────────────────────────────────────────

def download_dataset(url: str, dest: str) -> None:
    if Path(dest).exists():
        print(f"[skip] {dest} already downloaded.")
        return
    print(f"[download] Fetching dataset from:\n  {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    print(f"[download] Saved to {dest}")

# ─── 2. EXTRACT & ORGANISE ────────────────────────────────────────────────────

def extract_and_organise(zip_path: str, target_dir: Path) -> None:
    if target_dir.exists():
        print(f"[skip] {target_dir} already extracted.")
        return
    print(f"[extract] Unzipping {zip_path} …")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall("_tmp_dataset")

    tmp = Path("_tmp_dataset")

    # Roboflow exports already contain train/valid/test sub-dirs with
    # images/ and labels/ inside each. Mirror that into DATASET_DIR.
    split_map = {"train": "train", "valid": "val", "test": "test"}
    for src_split, dst_split in split_map.items():
        for sub in ("images", "labels"):
            src = tmp / src_split / sub
            if not src.exists():
                continue
            dst = target_dir / dst_split / sub
            dst.mkdir(parents=True, exist_ok=True)
            for f in src.iterdir():
                shutil.copy2(f, dst / f.name)

    shutil.rmtree(tmp)
    print(f"[extract] Dataset organised under {target_dir}/")

# ─── 3. GENERATE data.yaml ────────────────────────────────────────────────────

def write_yaml(dataset_dir: Path) -> Path:
    yaml_path = dataset_dir / "data.yaml"
    if yaml_path.exists():
        print(f"[skip] {yaml_path} already exists.")
        return yaml_path

    # Resolve absolute paths so YOLO never has path confusion
    cfg = {
        "path":  str(dataset_dir.resolve()),
        "train": "train/images",
        "val":   "val/images",
        "test":  "test/images",
        "nc":    1,
        "names": ["pothole"],
    }
    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    print(f"[yaml] Written → {yaml_path}")
    return yaml_path

# ─── 4 & 5. TRAIN (GPU auto-detect) ──────────────────────────────────────────

def train(yaml_path: Path) -> None:
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"[train] Device → {'GPU (CUDA)' if device == '0' else 'CPU'}")

    model = YOLO(MODEL_BASE)  # downloads yolov8n.pt on first run
    model.train(
        data    = str(yaml_path),
        epochs  = EPOCHS,
        imgsz   = IMG_SIZE,
        batch   = BATCH,
        device  = device,
        project = "runs/pothole",
        name    = "exp",
        exist_ok= True,
    )
    print("[done] Training complete. Results saved in runs/pothole/exp/")

# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    download_dataset(DATASET_URL, DATASET_ZIP)
    extract_and_organise(DATASET_ZIP, DATASET_DIR)
    yaml_path = write_yaml(DATASET_DIR)
    train(yaml_path)
