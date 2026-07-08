"""
app.py – NeuroScan AI Flask application entry point.

Routes
------
GET  /                   → redirect to login
GET  /login              → login page
POST /login              → authenticate user
GET  /register           → register page
POST /register           → create user
GET  /logout             → clear session
GET  /dashboard          → main dashboard (auth required)
POST /load-model         → load U-Net into memory
POST /upload             → upload + analyse MRI image  (includes Gemini report)
POST /generate-report    → generate Gemini medical report for given metrics
POST /chatbot            → AI chatbot endpoint
"""

from __future__ import annotations

import os
import re
import json
import uuid
import sqlite3
import hashlib
import logging
from pathlib import Path
from functools import wraps

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    jsonify,
    send_from_directory,
    flash,
)
from werkzeug.utils import secure_filename

# ─────────────────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s – %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULTS_FOLDER = BASE_DIR / "static" / "results"
DB_PATH = BASE_DIR / "users.db"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

for d in (UPLOAD_FOLDER, RESULTS_FOLDER):
    d.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "neuroscan-ai-super-secret-2024")
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB


# ─────────────────────────────────────────────────────────────────────────────
# Database helpers
# ─────────────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create users table if it does not exist."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                name     TEXT    NOT NULL,
                email    TEXT    NOT NULL UNIQUE,
                password TEXT    NOT NULL,
                created  DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()
    logger.info("Database initialised at %s", DB_PATH)


def hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()


def get_user(email: str) -> dict | None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    return dict(row) if row else None


def create_user(name: str, email: str, password: str) -> bool:
    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
                (name, email, hash_password(password)),
            )
            conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False   # duplicate email


# ─────────────────────────────────────────────────────────────────────────────
# Auth decorator
# ─────────────────────────────────────────────────────────────────────────────

def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ─────────────────────────────────────────────────────────────────────────────
# Routes – Auth
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = get_user(email)
        if user and user["password"] == hash_password(password):
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            session["user_email"] = user["email"]
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "error")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        pw2 = request.form.get("confirm_password", "")

        if not all([name, email, pw]):
            flash("All fields are required.", "error")
        elif not re.match(r"[^@]+@[^@]+\.[^@]+", email):
            flash("Enter a valid email address.", "error")
        elif pw != pw2:
            flash("Passwords do not match.", "error")
        elif len(pw) < 6:
            flash("Password must be at least 6 characters.", "error")
        elif create_user(name, email, pw):
            flash("Account created! Please log in.", "success")
            return redirect(url_for("login"))
        else:
            flash("Email already registered.", "error")
    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ─────────────────────────────────────────────────────────────────────────────
# Routes – Dashboard
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template(
        "dashboard.html",
        user_name=session.get("user_name", "User"),
        user_email=session.get("user_email", ""),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Routes – Model & Segmentation
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/load-model", methods=["POST"])
@login_required
def load_model_route():
    try:
        from utils.prediction import load_model
        info = load_model()
        return jsonify({"success": True, **info})
    except Exception as exc:
        logger.exception("Model load failed")
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/upload", methods=["POST"])
@login_required
def upload():
    """Upload MRI image, run segmentation, return JSON result."""
    if "mri_image" not in request.files:
        return jsonify({"success": False, "error": "No file part in request."}), 400

    file = request.files["mri_image"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": f"Unsupported format. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        }), 400

    uid = uuid.uuid4().hex[:12]
    ext = file.filename.rsplit(".", 1)[1].lower()
    safe_name = f"mri_{uid}.{ext}"
    save_path = UPLOAD_FOLDER / safe_name
    file.save(save_path)
    logger.info("Saved upload: %s", save_path)

    from utils.prediction import run_segmentation
    result = run_segmentation(save_path)

    if result.get("error"):
        return jsonify({"success": False, "error": result["error"]}), 500

    medical = result.get("medical_report", {})

    return jsonify({
        "success": True,
        "upload_filename": safe_name,
        "result_url": url_for("static", filename=f"results/{result['result_filename']}"),
        "mask_url": url_for("static", filename=f"results/{result['mask_filename']}"),
        "upload_url": url_for("static", filename=f"uploads/{safe_name}"),
        "tumor_detected": result["tumor_detected"],
        "confidence": result["confidence"],
        "tumor_area_pct": result["tumor_area_pct"],
        "classification_type": result.get("classification_type"),
        # ── Gemini AI Medical Report ─────────────────────────────────────
        "report": {
            "tumor_analysis": medical.get("tumor_analysis", ""),
            "severity": medical.get("severity", "–"),
            "severity_color": medical.get("severity_color", "#888"),
            "probable_type": medical.get("probable_type", ""),
            "treatment": medical.get("treatment", []),
            "report": medical.get("report", ""),
            "next_steps": medical.get("next_steps", []),
            "source": medical.get("source", "fallback"),
        },
    })


@app.route("/generate-report", methods=["POST"])
@login_required
def generate_report():
    """
    Generate (or re-generate) a Gemini medical report from segmentation metrics.
    Accepts JSON: { tumor_detected, confidence, tumor_area_pct }
    """
    data = request.get_json(force=True)
    try:
        from utils.gemini_report import generate_medical_report
        report = generate_medical_report({
            "tumor_detected": bool(data.get("tumor_detected", False)),
            "confidence": float(data.get("confidence", 0)),
            "tumor_area_pct": float(data.get("tumor_area_pct", 0)),
            "classification_type": data.get("classification_type", "Unknown"),
        })
        return jsonify({"success": True, **report})
    except Exception as exc:
        logger.exception("Report generation failed")
        return jsonify({"success": False, "error": str(exc)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# Routes – AI Chatbot
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are NeuroScan AI, an expert neuro-oncology assistant. "
    "Help users understand MRI brain tumor segmentation results, treatment options, "
    "and related medical questions clearly and compassionately. "
    "Always recommend consulting a qualified medical professional for clinical decisions."
)


@app.route("/chatbot", methods=["POST"])
@login_required
def chatbot():
    data = request.get_json(force=True)
    user_msg = (data.get("message") or "").strip()
    if not user_msg:
        return jsonify({"reply": "Please enter a message."}), 400

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if api_key:
        reply = _gemini_chat(api_key, user_msg)
    else:
        reply = _fallback_chat(user_msg)

    return jsonify({"reply": reply})


def _gemini_chat(api_key: str, user_msg: str) -> str:
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash",
            system_instruction=SYSTEM_PROMPT,
        )
        response = model.generate_content(user_msg)
        return response.text.strip()
    except Exception as exc:
        logger.warning("Gemini API error: %s – falling back.", exc)
        return _fallback_chat(user_msg)


def _fallback_chat(msg: str) -> str:
    """Rule-based fallback when Gemini API key is absent or quota exceeded."""
    msg_lc = msg.lower()
    if any(w in msg_lc for w in ["glioblastoma", "gbm"]):
        return (
            "Glioblastoma Multiforme (GBM) is the most aggressive primary brain tumor. "
            "Standard treatment includes surgical resection, radiation therapy (60 Gy over 6 weeks), "
            "and temozolomide chemotherapy. Bevacizumab may be added for recurrent cases. "
            "Clinical trials are actively investigating immunotherapy options."
        )
    if any(w in msg_lc for w in ["treatment", "therapy", "chemotherapy", "radiation"]):
        return (
            "Brain tumor treatment depends on type, grade, and location. Common approaches include: "
            "1) Surgery to remove as much tumor as safely possible. "
            "2) Radiation therapy targeting residual tumor cells. "
            "3) Chemotherapy (e.g., temozolomide for gliomas). "
            "4) Targeted therapy or immunotherapy for specific tumor profiles. "
            "A multidisciplinary team reviews each case individually."
        )
    if any(w in msg_lc for w in ["u-net", "unet", "model", "segmentation", "ai", "deep learning"]):
        return (
            "NeuroScan AI uses a U-Net convolutional neural network for brain tumor segmentation. "
            "U-Net employs an encoder-decoder architecture with skip connections that preserve fine spatial details. "
            "It was trained on annotated MRI scans to produce pixel-accurate binary tumor masks. "
            "The model accepts 256×256 grayscale MRI slices and outputs a probability map thresholded at 0.5."
        )
    if any(w in msg_lc for w in ["symptom", "sign", "headache", "seizure", "nausea"]):
        return (
            "Common brain tumor symptoms include persistent headaches (especially in the morning), "
            "seizures, cognitive or personality changes, weakness in limbs, vision or speech difficulties, "
            "and nausea/vomiting. These symptoms vary significantly by tumor location and size. "
            "Early medical evaluation is critical."
        )
    if any(w in msg_lc for w in ["mri", "scan", "imaging", "result"]):
        return (
            "MRI (Magnetic Resonance Imaging) is the gold standard for brain tumor imaging. "
            "T1-weighted contrast-enhanced images highlight tumor boundaries, while T2/FLAIR sequences "
            "reveal edema and infiltration zones. The segmented mask produced by NeuroScan AI should always "
            "be reviewed by a qualified radiologist and neuro-oncologist."
        )
    return (
        "I'm NeuroScan AI, your neuro-oncology assistant. I can help you understand your segmentation results, "
        "explain brain tumor types and grades, discuss treatment options, or answer general questions about "
        "brain MRI imaging. What would you like to know? "
        "(Set GEMINI_API_KEY in your environment for full AI responses.)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_db()
    logger.info("Starting NeuroScan AI on http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)
