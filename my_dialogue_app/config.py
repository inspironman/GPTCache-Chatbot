import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

# Load .env from app directory first, then repo root
load_dotenv(BASE_DIR / ".env")
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

SQLITE_PATH = Path(os.getenv("SQLITE_PATH", str(DATA_DIR / "cache.db")))
FAISS_PATH = Path(os.getenv("FAISS_PATH", str(DATA_DIR / "faiss.index")))

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_BASE_URL = os.getenv(
    "GROQ_BASE_URL", "https://api.groq.com/openai/v1/chat/completions"
)

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "paraphrase-albert-small-v2"
)
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.72"))
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "5000"))

# Never hardcode a predictable secret in source control
SESSION_SECRET_KEY = os.getenv("SESSION_SECRET_KEY") or secrets.token_urlsafe(32)
