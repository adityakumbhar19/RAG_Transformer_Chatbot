
from pathlib import Path
from typing import Any
from uuid import UUID

import chromadb

from app.core.config import settings


def get_chroma_path() -> Path:
    """Resolve Chroma storage relative to the project root."""

    configured_path = Path(settings.chroma_path)

    if configured_path.is_absolute():
        return configured_path.resolve()

    project_root = Path(__file__).resolve().parents[3]
    return (project_root / configured_path).resolve()


def get_chroma_collection():
    """Get or create the persistent Chroma collection."""

    client = chromadb.PersistentClient(
        path=str(get_chroma_path())
    )

    return client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> int:
    """Insert or update chunks and their embeddings in Chroma."""

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks must match number of embeddings."
        )

    if not chunks:
        return 0

    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        metadata = chunk["metadata"]

        document_id = metadata["document_id"]
        page = metadata["page"]
        chunk_index = metadata["chunk_index"]

        chunk_id = (
            f"{document_id}:p{page}:c{chunk_index}"
        )

        ids.append(chunk_id)
        documents.append(chunk["text"])
        metadatas.append(metadata)

    collection = get_chroma_collection()

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return len(ids)


def delete_document_chunks(
    document_id: UUID,
    user_id: UUID,
) -> int:
    """Delete all vectors belonging to a user's document."""

    collection = get_chroma_collection()

    existing = collection.get(
        where={
            "$and": [
                {"document_id": str(document_id)},
                {"user_id": str(user_id)},
            ]
        },
        include=[],
    )

    ids = existing["ids"]

    if ids:
        collection.delete(ids=ids)

    return len(ids)

def get_all_chunks(
    user_id: UUID | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve all indexed chunks from ChromaDB.

    If user_id is provided, retrieve only that user's chunks.
    """

    collection = get_chroma_collection()

    query_args = {
        "include": ["documents", "metadatas"],
    }

    if user_id is not None:
        query_args["where"] = {
            "user_id": str(user_id),
        }

    results = collection.get(**query_args)

    documents = results.get("documents") or []
    metadatas = results.get("metadatas") or []

    chunks = []

    for text, metadata in zip(documents, metadatas):
        if not text or not metadata:
            continue

        chunks.append({
            "text": text,
            "metadata": metadata,
        })

    return chunks


def search_similar_chunks(
    query_embedding: list[float],
    user_id: UUID,
    top_k: int = 6,
    filters: dict[str, Any] | None = None,
    sources: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Perform user-scoped semantic search with optional filters."""

    if not query_embedding:
        raise ValueError("Query embedding cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    conditions: list[dict[str, Any]] = [
        {"user_id": str(user_id)}
    ]

    if filters:
        for key, value in filters.items():
            if value is not None:
                conditions.append({key: value})

    if sources is not None:
        if not sources:
            return []

        conditions.append({"source": {"$in": list(sources)}})

    where = (
        conditions[0]
        if len(conditions) == 1
        else {"$and": conditions}
    )

    collection = get_chroma_collection()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]
    distances = results.get("distances") or [[]]

    hits = []

    for document, metadata, distance in zip(
        documents[0],
        metadatas[0],
        distances[0],
    ):
        if not document or not metadata:
            continue

        hits.append({
            "text": document,
            "metadata": metadata,
            "source": metadata.get("source"),
            "page": metadata.get("page"),
            "distance": distance,
            "semantic_score": 1.0 - distance,
            "retrieval_sources": ["vector"],
        })

    return hits


