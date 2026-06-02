"""
app.py
------
Flask web application for the Pothole Detection system.

Routes:
  GET  /            → Upload page
  POST /predict     → Run inference, save to DB, redirect to result
  GET  /result/<id> → Show prediction result
  GET  /dashboard   → Statistics overview
  GET  /history     → Full prediction history table
  GET  /accuracy    → Model accuracy / training info page
  GET  /uploads/<f> → Serve uploaded images
"""

import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from flask import (Flask, flash, redirect, render_template,
                   request, send_from_directory, url_for)
from werkzeug.utils import secure_filename

import predict as pred_module

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "pothole-detector-secret-2024")

UPLOAD_FOLDER   = Path("uploads")
ALLOWED_EXT     = {"jpg", "jpeg", "png", "bmp", "webp"}
DB_PATH         = "pothole_history.db"

UPLOAD_FOLDER.mkdir(exist_ok=True)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB


# ── Database ──────────────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id          TEXT PRIMARY KEY,
                filename    TEXT NOT NULL,
                label       TEXT NOT NULL,
                confidence  REAL NOT NULL,
                pothole     INTEGER NOT NULL,
                raw_score   REAL NOT NULL,
                created_at  TEXT NOT NULL
            )
        """)
    print("[db] Database initialised.")


def save_prediction(pred_id: str, filename: str, result: dict):
    with get_db() as conn:
        conn.execute(
            """INSERT INTO predictions
               (id, filename, label, confidence, pothole, raw_score, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (pred_id, filename, result["label"], result["confidence"],
             int(result["pothole"]), result["raw_score"],
             datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )


def get_stats() -> dict:
    with get_db() as conn:
        total    = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        potholes = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE pothole=1").fetchone()[0]
        normal   = total - potholes
    return {"total": total, "potholes": potholes, "normal": normal}


# ── File helpers ──────────────────────────────────────────────────────────────

def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def _unique_filename(original: str) -> str:
    ext = Path(original).suffix.lower()
    return f"{uuid.uuid4().hex}{ext}"


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    file = request.files.get("image")
    if not file or file.filename == "":
        flash("Please select an image file.", "warning")
        return redirect(url_for("index"))

    if not _allowed(file.filename):
        flash("Unsupported file type. Use JPG, PNG, BMP, or WEBP.", "danger")
        return redirect(url_for("index"))

    filename = _unique_filename(secure_filename(file.filename))
    filepath = UPLOAD_FOLDER / filename
    file.save(str(filepath))

    try:
        result = pred_module.predict(str(filepath))
    except FileNotFoundError as e:
        flash(str(e), "danger")
        return redirect(url_for("index"))
    except Exception as e:
        flash(f"Prediction error: {e}", "danger")
        return redirect(url_for("index"))

    pred_id = uuid.uuid4().hex
    save_prediction(pred_id, filename, result)
    return redirect(url_for("result", pred_id=pred_id))


@app.route("/result/<pred_id>")
def result(pred_id: str):
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id=?", (pred_id,)).fetchone()
    if row is None:
        flash("Result not found.", "warning")
        return redirect(url_for("index"))
    return render_template("result.html", row=row)


@app.route("/dashboard")
def dashboard():
    stats = get_stats()
    with get_db() as conn:
        recent = conn.execute(
            "SELECT * FROM predictions ORDER BY created_at DESC LIMIT 5"
        ).fetchall()
    return render_template("dashboard.html", stats=stats, recent=recent)


@app.route("/history")
def history():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY created_at DESC"
        ).fetchall()
    return render_template("history.html", rows=rows)


@app.route("/accuracy")
def accuracy():
    import json
    metrics, curve_exists, cm_exists = {}, False, False
    metrics_path = Path("training/metrics.json")
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
        curve_exists = Path("training/training_curves.png").exists()
        cm_exists    = Path("training/confusion_matrix.png").exists()
    return render_template("accuracy.html", metrics=metrics,
                           curve_exists=curve_exists, cm_exists=cm_exists)


@app.route("/uploads/<filename>")
def uploaded_file(filename: str):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/training/<filename>")
def training_file(filename: str):
    return send_from_directory("training", filename)


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="0.0.0.0", port=5000)
