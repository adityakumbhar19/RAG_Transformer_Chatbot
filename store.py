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


def embed_documents(texts: list[str]) -> list[list[float]]:
    return get_embedder().encode(
        texts, normalize_embeddings=True, batch_size=32
    ).tolist()


def embed_query(query: str) -> list[float]:
    return get_embedder().encode(
        config.QUERY_PREFIX + query, normalize_embeddings=True
    ).tolist()
