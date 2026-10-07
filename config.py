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
TOP_K = 3              # fewer chunks = shorter prompt = faster answer (was 4)

# Local LLM via Hugging Face Transformers (downloads automatically on first run)
# ~2GB RAM  -> "Qwen/Qwen2.5-0.5B-Instruct"   (fastest, simplest answers)
# ~4-8GB RAM -> "Qwen/Qwen2.5-1.5B-Instruct"  (good balance, default)
# ~8GB+ RAM -> "microsoft/Phi-3-mini-4k-instruct" (better answers, slower)
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 250   # shorter answers generate faster (was 400)
TEMPERATURE = 0        # 0 = greedy decoding (faster, deterministic); >0 = sampling (slower)
USE_DYNAMIC_QUANTIZATION = True  # int8 weights on CPU: noticeably faster, small quality loss
NUM_THREADS = 0        # 0 = use all CPU cores; set a number to cap it

# Embedding batching (ingestion speed/memory tuning for large or many PDFs)
EMBED_BATCH_SIZE = 64   # chunks embedded per batch; raise for speed if RAM allows,
                        # lower (e.g. 16) if you run out of memory on huge PDFs