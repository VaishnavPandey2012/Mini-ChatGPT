"""
config.py — Central configuration for Mini-ChatGPT.

ALL secrets come from environment variables.
Locally: copy .env.example to .env and fill it in.
On Render: set the vars in the dashboard Environment tab.
"""
import os
from dotenv import load_dotenv

load_dotenv()   # no-op when vars are already set (e.g. on Render)

# ── Flask ────────────────────────────────────────────────────────────────────
SECRET_KEY = os.environ.get("SECRET_KEY", "dev-only-change-me")
FLASK_ENV  = os.environ.get("FLASK_ENV", "development")
DEBUG      = FLASK_ENV == "development"

# ── Credentials  (never hardcoded — come from environment) ──────────────────
ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")
USER_USERNAME  = os.environ.get("USER_USERNAME",  "user")
USER_PASSWORD  = os.environ.get("USER_PASSWORD",  "")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR   = os.path.join(BASE_DIR, "model")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

MODEL_PATH   = os.path.join(MODEL_DIR,   "language_model.pt")
VOCAB_PATH   = os.path.join(MODEL_DIR,   "vocabulary.pkl")
META_PATH    = os.path.join(MODEL_DIR,   "model_meta.json")
CORPUS_FILE  = os.path.join(DATASET_DIR, "corpus.txt")
LEARN_BUFFER = os.path.join(DATASET_DIR, "learn_buffer.json")
USERS_FILE   = os.path.join(BASE_DIR,    "users.json")

# ── Model hyper-parameters ───────────────────────────────────────────────────
EMBEDDING_DIM  = 128
HIDDEN_DIM     = 256
NUM_LAYERS     = 2
DROPOUT        = 0.3
MAX_VOCAB_SIZE = 8_000

# ── Training ─────────────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 30
BATCH_SIZE      = 128
LEARNING_RATE   = 0.001
NUM_EPOCHS      = 10
CLIP_GRAD       = 5.0

# ── Online learning ───────────────────────────────────────────────────────────
ONLINE_BUFFER_SIZE     = 50      # clean examples needed before an update step
ONLINE_LEARNING_RATE   = 0.0001  # tiny LR so live interactions don't destabilise
ONLINE_STEPS_PER_BATCH = 3
ONLINE_MIN_INTERVAL_S  = 600    # 10-minute cooldown between updates

# ── Generation ───────────────────────────────────────────────────────────────
DEFAULT_TEMPERATURE = 0.8
DEFAULT_MAX_TOKENS  = 120
TOP_K               = 40

# ── Wikipedia downloader ──────────────────────────────────────────────────────
DEFAULT_TOPICS = [
    "Artificial intelligence", "Machine learning", "Deep learning",
    "Natural language processing", "Neural network",
    "Python programming language", "Computer science",
    "Mathematics", "Physics", "History",
]
MAX_ARTICLES_PER_TOPIC = 3
