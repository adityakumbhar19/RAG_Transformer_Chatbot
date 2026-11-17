from collections import Counter
import chromadb
from sentence_transformers import SentenceTransformer
import config

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBED_MODEL)
    return _embedder


def get_collection():
    client = chromadb.PersistentClient(path=config.DB_DIR)
    return client.get_or_create_collection(
        config.COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def embed_documents(texts: list[str], progress_cb=None) -> list[list[float]]:
    """Embeds texts in batches (config.EMBED_BATCH_SIZE at a time) instead of
    all at once. This keeps memory use flat for very large PDFs and lets the
    caller report progress batch-by-batch via progress_cb(done, total_batches).
    """
    embedder = get_embedder()
    batch_size = config.EMBED_BATCH_SIZE
    vectors: list[list[float]] = []
    total_batches = max(1, (len(texts) + batch_size - 1) // batch_size)

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        vecs = embedder.encode(batch, normalize_embeddings=True, batch_size=batch_size)
        vectors.extend(vecs.tolist())
        if progress_cb:
            progress_cb(i // batch_size + 1, total_batches)

    return vectors


def embed_query(query: str) -> list[float]:
    return get_embedder().encode(
        config.QUERY_PREFIX + query, normalize_embeddings=True
    ).tolist()


def list_sources() -> dict[str, int]:
    """Returns {filename: chunk_count} for every PDF currently indexed."""
    col = get_collection()
    data = col.get(include=["metadatas"])
    return dict(Counter(m["source"] for m in data["metadatas"]))


def delete_source(source: str) -> None:
    """Removes every chunk belonging to one indexed PDF."""
    get_collection().delete(where={"source": source})
    import redis_cache

    redis_cache.bump_corpus_version()
    from rag import refresh_keyword_index

    refresh_keyword_index()