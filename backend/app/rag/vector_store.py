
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
