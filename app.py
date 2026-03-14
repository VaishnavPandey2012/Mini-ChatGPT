"""
app.py — Mini-ChatGPT Flask application.

Security changes vs original
─────────────────────────────
* Credentials come from environment variables (never hardcoded).
* No demo hints on the login page.
* Secure session cookie flags in production.
* X-Frame-Options / X-Content-Type headers on every response.

New features
────────────
* Online learning: safe interactions are buffered and used to
  incrementally fine-tune the model (safety-filtered).
* /api/feedback endpoint lets the UI send thumbs-up / thumbs-down.
"""

import os
import logging
import threading
from functools import wraps
from typing import Any, Dict

from flask import (
    Flask, render_template, request, redirect,
    url_for, session, jsonify, after_this_request
)

import config
from model_utils import generate_response, find_relevant_context, load_model
from wiki_downloader import WikiDownloader
from train_model import Trainer

# ─────────────────────────────────────────────────────────────────────────────
# App bootstrap
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = config.SECRET_KEY

# Secure cookie flags in production
if not config.DEBUG:
    app.config.update(
        SESSION_COOKIE_HTTPONLY = True,
        SESSION_COOKIE_SAMESITE = "Lax",
        SESSION_COOKIE_SECURE   = True,   # requires HTTPS (Render provides this)
    )

# ─────────────────────────────────────────────────────────────────────────────
# Security headers on every response
# ─────────────────────────────────────────────────────────────────────────────

@app.after_request
def add_security_headers(response):
    response.headers["X-Frame-Options"]        = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"]        = "strict-origin-when-cross-origin"
    return response

# ─────────────────────────────────────────────────────────────────────────────
# Shared in-process state
# ─────────────────────────────────────────────────────────────────────────────

_model_state: Dict[str, Any] = {
    "model": None, "vocab": None, "meta": None, "device": None,
}

training_status: Dict[str, Any] = {
    "is_training": False, "progress": 0, "loss": None,
    "epochs_done": 0, "total_epochs": config.NUM_EPOCHS,
    "message": "No training started yet.", "logs": [],
}

download_status: Dict[str, Any] = {
    "is_downloading": False, "progress": 0, "message": "", "logs": [],
}

_train_lock    = threading.Lock()
_download_lock = threading.Lock()

# Pending exchange for online learning (keyed by session)
_pending_exchanges: Dict[str, dict] = {}

# ─────────────────────────────────────────────────────────────────────────────
# Model loading at startup
# ─────────────────────────────────────────────────────────────────────────────

def _load_model_into_state():
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, meta = load_model(device)
    _model_state.update(model=model, vocab=vocab, meta=meta, device=device)
    if model:
        logger.info("Model loaded — vocab=%d, epoch=%d", len(vocab), meta["epoch"])
    else:
        logger.info("No saved model found.")


_load_model_into_state()

# ─────────────────────────────────────────────────────────────────────────────
# Online learner (starts background thread)
# ─────────────────────────────────────────────────────────────────────────────

from online_learner import OnlineLearner
_online_learner = OnlineLearner(_model_state)

# ─────────────────────────────────────────────────────────────────────────────
# Auth helpers
# ─────────────────────────────────────────────────────────────────────────────

def _check_credentials(username: str, password: str) -> str:
    """
    Return role ("admin" | "user") if credentials match, else "".
    Checks environment-variable credentials first, then users.json fallback.
    """
    if not username or not password:
        return ""

    # Environment-variable credentials (primary — set these on Render)
    if username == config.ADMIN_USERNAME and config.ADMIN_PASSWORD:
        if password == config.ADMIN_PASSWORD:
            return "admin"
    if username == config.USER_USERNAME and config.USER_PASSWORD:
        if password == config.USER_PASSWORD:
            return "user"

    # users.json fallback (useful when env vars are not set locally)
    import json, os as _os
    if _os.path.exists(config.USERS_FILE):
        try:
            with open(config.USERS_FILE) as f:
                users = json.load(f)
            u = users.get(username, {})
            if u.get("password") == password:
                return u.get("role", "user")
        except Exception:
            pass

    return ""

# ─────────────────────────────────────────────────────────────────────────────
# Decorators
# ─────────────────────────────────────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "username" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if session.get("role") != "admin":
            return jsonify({"error": "Admin access required"}), 403
        return f(*args, **kwargs)
    return decorated

# ─────────────────────────────────────────────────────────────────────────────
# Auth routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if "username" in session:
        return redirect(url_for("admin") if session.get("role") == "admin" else url_for("chat"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        role     = _check_credentials(username, password)

        if role:
            session["username"] = username
            session["role"]     = role
            return redirect(url_for("admin") if role == "admin" else url_for("chat"))
        error = "Invalid credentials."   # deliberately vague

    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ─────────────────────────────────────────────────────────────────────────────
# Chat routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/chat")
@login_required
def chat():
    model_ready = _model_state["model"] is not None
    return render_template(
        "chat.html",
        username    = session["username"],
        role        = session.get("role", "user"),
        model_ready = model_ready,
        model_meta  = _model_state["meta"] or {},
        buffer_size = _online_learner.buffer_size(),
    )


@app.route("/api/chat", methods=["POST"])
@login_required
def api_chat():
    data        = request.get_json(silent=True) or {}
    user_msg    = data.get("message", "").strip()
    temperature = float(data.get("temperature", config.DEFAULT_TEMPERATURE))
    temperature = max(0.1, min(temperature, 2.0))

    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    model  = _model_state["model"]
    vocab  = _model_state["vocab"]
    device = _model_state["device"]

    if model is None or vocab is None:
        return jsonify({
            "response": (
                "⚠️  No AI model is loaded yet.\n\n"
                "Please ask the admin to download Wikipedia data and train the model."
            ),
            "seed": "",
        })

    seed = find_relevant_context(user_msg, config.CORPUS_FILE) or user_msg

    try:
        response = generate_response(
            model=model, vocab=vocab, seed_text=seed,
            max_tokens=config.DEFAULT_MAX_TOKENS,
            temperature=temperature, top_k=config.TOP_K, device=device,
        )
    except Exception as e:
        logger.exception("Generation error")
        return jsonify({"error": f"Generation failed: {e}"}), 500

    if response:
        response = response[0].upper() + response[1:]
        if not response.endswith((".", "!", "?")):
            response += "."

    # Store pending exchange so /api/feedback can decide whether to learn
    session_id = session.get("username", "anon")
    _pending_exchanges[session_id] = {
        "user": user_msg,
        "ai":   response,
    }

    return jsonify({"response": response, "seed": seed[:80]})


@app.route("/api/feedback", methods=["POST"])
@login_required
def api_feedback():
    """
    POST { "thumbs": "up" | "down" }

    Thumbs-up  → try to add the last exchange to the learning buffer
    Thumbs-down → discard it
    """
    data       = request.get_json(silent=True) or {}
    vote       = data.get("thumbs", "")
    session_id = session.get("username", "anon")
    exchange   = _pending_exchanges.pop(session_id, None)

    if vote == "up" and exchange:
        accepted = _online_learner.add_exchange(
            exchange["user"], exchange["ai"]
        )
        return jsonify({
            "status":   "buffered" if accepted else "filtered",
            "buf_size": _online_learner.buffer_size(),
        })

    return jsonify({"status": "discarded"})

# ─────────────────────────────────────────────────────────────────────────────
# Admin routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/admin")
@login_required
def admin():
    if session.get("role") != "admin":
        return redirect(url_for("chat"))
    downloader = WikiDownloader()
    return render_template(
        "admin.html",
        username        = session["username"],
        dataset_stats   = downloader.get_dataset_stats(),
        model_meta      = _model_state["meta"] or {},
        default_topics  = config.DEFAULT_TOPICS,
        training_status = training_status,
        buffer_size     = _online_learner.buffer_size(),
    )


@app.route("/api/download", methods=["POST"])
@login_required
@admin_required
def api_download():
    with _download_lock:
        if download_status.get("is_downloading"):
            return jsonify({"error": "Download already in progress"}), 409
        data    = request.get_json(silent=True) or {}
        topics  = data.get("topics", config.DEFAULT_TOPICS)
        max_per = int(data.get("max_per_topic", config.MAX_ARTICLES_PER_TOPIC))
        download_status.update(is_downloading=True, progress=0, message="Starting…", logs=[])

    def _run():
        def _cb(msg, pct):
            download_status["message"] = msg
            if pct >= 0:
                download_status["progress"] = pct
            download_status["logs"].append(msg)
        WikiDownloader().download_topics(topics, max_per, _cb)
        download_status["is_downloading"] = False

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"status": "download_started"})


@app.route("/api/train", methods=["POST"])
@login_required
@admin_required
def api_train():
    with _train_lock:
        if training_status.get("is_training"):
            return jsonify({"error": "Training already in progress"}), 409

    def _run():
        Trainer(training_status).run()
        _load_model_into_state()

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"status": "training_started"})


@app.route("/api/status")
@login_required
def api_status():
    return jsonify({
        "training":    training_status,
        "download":    download_status,
        "model_ready": _model_state["model"] is not None,
        "model_meta":  _model_state["meta"],
        "buf_size":    _online_learner.buffer_size(),
    })


@app.route("/api/dataset-stats")
@login_required
@admin_required
def api_dataset_stats():
    return jsonify(WikiDownloader().get_dataset_stats())

# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(config.MODEL_DIR,   exist_ok=True)
    os.makedirs(config.DATASET_DIR, exist_ok=True)
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=config.DEBUG, use_reloader=False)
