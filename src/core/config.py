import os
import re

from dotenv import load_dotenv

# Memuat isi dari file .env
load_dotenv()


def _env(name: str, default: str | None = None) -> str | None:
    """Baca env dengan prioritas `NUTRIGRAPH_<NAME>` lalu `<NAME>`."""
    return os.getenv(f"NUTRIGRAPH_{name}") or os.getenv(name) or default


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value or "").strip("_").lower()


def _collection_name(provider: str, model: str, dimensions: int) -> str:
    """Nama collection Chroma (maks 63 karakter), unik per model + dimensi."""
    prefix = "nutrigraph_"
    suffix = f"_{dimensions}"
    room = max(1, 63 - len(prefix) - len(suffix))
    return prefix + _slug(f"{provider}_{model}")[:room] + suffix


class Settings:
    """Kelas terpusat untuk menyimpan semua konfigurasi proyek."""

    # API Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    USDA_API_KEY = os.getenv("USDA_API_KEY")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

    # Path Direktori
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    CHROMA_DB_DIR = _env("CHROMA_DB_DIR", os.path.join(BASE_DIR, "data", "chroma_db"))
    CHECKPOINT_DB_PATH = _env(
        "CHECKPOINT_DB_PATH",
        os.path.join(BASE_DIR, "data", "checkpoints", "checkpoints.sqlite"),
    )
    CACHE_DIR = _env("CACHE_DIR", os.path.join(BASE_DIR, "data", "cache"))
    NUTRITION_CSV_PATH = _env(
        "NUTRITION_CSV_PATH", os.path.join(BASE_DIR, "data", "nutrition.csv")
    )

    # Kemiripan minimum (0-1) fuzzy match ke CSV; lihat script/evaluate_local_lookup.py
    LOCAL_FUZZY_THRESHOLD = float(_env("LOCAL_FUZZY_THRESHOLD", "0.8") or 0.8)

    # Konfigurasi LLM
    LLM_MODEL = _env("LLM_MODEL", "openai/gpt-oss-20b")
    LLM_FALLBACK_MODEL = _env("LLM_FALLBACK_MODEL", "llama-3.3-70b-versatile")
    VLM_MODEL = _env("VLM_MODEL", "qwen/qwen3.8-27b")

    # Embedding: default OpenRouter (tanpa kuota harian Gemini & tanpa model lokal)
    EMBEDDING_PROVIDER = (_env("EMBEDDING_PROVIDER", "openrouter") or "openrouter").lower()

    # OpenRouter embeddings
    OPENROUTER_EMBEDDING_MODEL = _env(
        "OPENROUTER_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-8b:free"
    )
    OPENROUTER_EMBEDDING_DIMENSIONS = int(
        _env("OPENROUTER_EMBEDDING_DIMENSIONS", "4096") or 4096
    )
    OPENROUTER_EMBEDDING_BATCH_SIZE = int(
        _env("OPENROUTER_EMBEDDING_BATCH_SIZE", "64") or 64
    )
    OPENROUTER_EMBEDDING_DELAY = float(_env("OPENROUTER_EMBEDDING_DELAY", "4") or 4)
    OPENROUTER_EMBEDDING_TIMEOUT = float(
        _env("OPENROUTER_EMBEDDING_TIMEOUT", "60") or 60
    )
    OPENROUTER_EMBEDDING_MAX_RETRIES = int(
        _env("OPENROUTER_EMBEDDING_MAX_RETRIES", "4") or 4
    )

    # Google embeddings (opsional; aktifkan dengan NUTRIGRAPH_EMBEDDING_PROVIDER=google)
    GOOGLE_EMBEDDING_BATCH_SIZE = int(_env("EMBEDDING_BATCH_SIZE", "20") or 20)
    GOOGLE_EMBEDDING_BATCH_DELAY = float(_env("EMBEDDING_BATCH_DELAY", "15") or 15)
    GOOGLE_EMBEDDING_MAX_RETRIES = int(_env("EMBEDDING_MAX_RETRIES", "4") or 4)

    if EMBEDDING_PROVIDER == "google":
        EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "models/gemini-embedding-001")
        EMBEDDING_DIMENSIONS = int(_env("EMBEDDING_DIMENSIONS", "768") or 768)
        EMBEDDING_BATCH_SIZE = GOOGLE_EMBEDDING_BATCH_SIZE
        EMBEDDING_BATCH_DELAY = GOOGLE_EMBEDDING_BATCH_DELAY
        EMBEDDING_MAX_RETRIES = GOOGLE_EMBEDDING_MAX_RETRIES
    else:
        EMBEDDING_MODEL = OPENROUTER_EMBEDDING_MODEL
        EMBEDDING_DIMENSIONS = OPENROUTER_EMBEDDING_DIMENSIONS
        EMBEDDING_BATCH_SIZE = OPENROUTER_EMBEDDING_BATCH_SIZE
        EMBEDDING_BATCH_DELAY = OPENROUTER_EMBEDDING_DELAY
        EMBEDDING_MAX_RETRIES = OPENROUTER_EMBEDDING_MAX_RETRIES

    # Reranker OpenRouter
    RERANKER_MODEL = _env("RERANKER_MODEL", "cohere/rerank-v3.5")
    RERANKER_TIMEOUT = float(_env("RERANKER_TIMEOUT", "15") or 15)
    OPENROUTER_BASE_URL = _env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

    # Collection diturunkan dari provider + model + dimensi agar data antar-model
    # tidak tercampur (dimensi vektor berbeda tidak bisa berada di collection sama).
    CHROMA_COLLECTION = _env(
        "CHROMA_COLLECTION",
        _collection_name(EMBEDDING_PROVIDER, EMBEDDING_MODEL, EMBEDDING_DIMENSIONS),
    )

    # Reliability & context management
    LLM_MAX_RETRIES = int(_env("LLM_MAX_RETRIES", "1") or 1)
    NODE_MAX_ATTEMPTS = int(_env("NODE_MAX_ATTEMPTS", "2") or 2)
    MAX_HISTORY_TOKENS = int(_env("MAX_HISTORY_TOKENS", "3000") or 3000)
    MAX_CONTEXT_CHARS = int(_env("MAX_CONTEXT_CHARS", "6000") or 6000)
    MAX_CLARIFICATION_ROUNDS = int(_env("MAX_CLARIFICATION_ROUNDS", "3") or 3)
    CHECKPOINT_KEEP_THREADS = int(_env("CHECKPOINT_KEEP_THREADS", "200") or 200)


# Inisialisasi objek settings agar bisa diimpor ke file lain
settings = Settings()
