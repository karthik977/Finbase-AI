import os
from pathlib import Path

from dotenv import load_dotenv


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")
DATA_DIR = Path(os.getenv("DATA_DIR", BACKEND_DIR / "data"))
VECTOR_DB_PATH = Path(os.getenv("VECTOR_DB_PATH", BACKEND_DIR / "vector_store" / "finbase.sqlite3"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
TOP_K = int(os.getenv("TOP_K", "8"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.65"))
MIN_LEXICAL_MATCH = float(os.getenv("MIN_LEXICAL_MATCH", "0.40"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1050"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))
