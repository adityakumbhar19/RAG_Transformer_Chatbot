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
TOP_K = 4              # keep small: local models have short context + run slower

# Local LLM via Hugging Face Transformers (downloads automatically on first run)
# ~2GB RAM  -> "Qwen/Qwen2.5-0.5B-Instruct"   (fastest, simplest answers)
# ~4-8GB RAM -> "Qwen/Qwen2.5-1.5B-Instruct"  (good balance, default)
# ~8GB+ RAM -> "microsoft/Phi-3-mini-4k-instruct" (better answers, slower)
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 400
TEMPERATURE = 0.1