import os
from pathlib import Path

PDF_DIR = Path("data/pdfs")
DB_DIR = "chroma_db"
COLLECTION = "pdfs"

# Embeddings (local, CPU-friendly)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Chunking
CHUNK_SIZE = 800       # characters
CHUNK_OVERLAP = 100
TOP_K = 6              # retain enough adjacent chunks for tables and worked examples
# Minimum cosine similarity between a question and its best PDF chunk.
# Raise this to reject more unrelated questions; lower it for broader matching.
MIN_RELEVANCE_SCORE = 0.45

# Retrieval and reranking
HYBRID_ENABLED = True
RETRIEVE_CANDIDATES = 20
RERANK_ENABLED = True
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_EXPANSION_ENABLED = True
QUERY_EXPANSION_COUNT = 4
MULTI_QUERY_WORKERS = 4
QUERY_EXPANSION_MODE = os.getenv("QUERY_EXPANSION_MODE", "deterministic").lower()
METADATA_SCHEMA_VERSION = "date-ranges-v1"

# Local LLM via Hugging Face Transformers (downloads automatically on first run)
# ~2GB RAM  -> "Qwen/Qwen2.5-0.5B-Instruct"   (fastest, simplest answers)
# ~4-8GB RAM -> "Qwen/Qwen2.5-1.5B-Instruct"  (good balance, default)
# ~8GB+ RAM -> "microsoft/Phi-3-mini-4k-instruct" (better answers, slower)
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 2500  # allow complete worked examples and multi-step answers
TEMPERATURE = 0        # 0 = greedy decoding (faster, deterministic); >0 = sampling (slower)
USE_DYNAMIC_QUANTIZATION = True  # int8 weights on CPU: noticeably faster, small quality loss
NUM_THREADS = 0        # 0 = use all CPU cores; set a number to cap it

# Embedding batching (ingestion speed/memory tuning for large or many PDFs)
EMBED_BATCH_SIZE = 64   # chunks embedded per batch; raise for speed if RAM allows,
                        # lower (e.g. 16) if you run out of memory on huge PDFs

# PDF extraction. OCR is opt-in because it requires a local Tesseract install.
OCR_ENABLED = os.getenv("OCR_ENABLED", "false").lower() in {"1", "true", "yes"}
OCR_LANG = os.getenv("OCR_LANG", "eng")
OCR_DPI = int(os.getenv("OCR_DPI", "180"))
TABLE_EXTRACTION_ENABLED = os.getenv("TABLE_EXTRACTION_ENABLED", "true").lower() in {
    "1", "true", "yes"
}

# Model provider. The local provider remains the default; the hosted provider
# is optional and requires an OpenAI-compatible endpoint and API key.
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "local").lower()
HOSTED_MODEL = os.getenv("HOSTED_MODEL", "")
HOSTED_BASE_URL = os.getenv("HOSTED_BASE_URL", "")
HOSTED_API_KEY = os.getenv("HOSTED_API_KEY", "")
HOSTED_TIMEOUT_SECONDS = int(os.getenv("HOSTED_TIMEOUT_SECONDS", "30"))

# Evaluation and application settings.
EVAL_DATASET = Path(os.getenv("EVAL_DATASET", "evaluation/questions.jsonl"))
TOOL_TIMEOUT_SECONDS = int(os.getenv("TOOL_TIMEOUT_SECONDS", "10"))
ALLOW_WRITE_TOOLS = os.getenv("ALLOW_WRITE_TOOLS", "false").lower() in {"1", "true", "yes"}

# ---------------------------------------------------------------------------
# Redis answer cache (skips the slow LLM step for repeated questions)
# If Redis isn't running, the app still works — it just doesn't cache.
# ---------------------------------------------------------------------------
CACHE_ENABLED = True
REDIS_URL = os.getenv("REDIS_URL", "")          # e.g. redis://:password@host:6379/0 (overrides host/port)
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
CACHE_TTL_SECONDS = 24 * 60 * 60                # cached answers expire after 24 hours
SHOW_RESPONSE_INFO = True                       # small "cached / generated in Xs" line under answers

# ---------------------------------------------------------------------------
# Postgres: saves chats permanently (survive refresh / restart).
# If Postgres isn't reachable the app still works, with chats kept in memory only.
# Put your own password in the URL (or set the DATABASE_URL environment variable).
# The database "cognis" and its tables are created automatically on first run.
# ---------------------------------------------------------------------------
DB_ENABLED = True
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/cognis")
MAX_CHATS_LOADED = 50   # how many recent chats to load into the sidebar at startup