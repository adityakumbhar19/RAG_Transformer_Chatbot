
from typing import Any
from uuid import UUID

from app.core.config import settings
from app.rag.embeddings import OpenAIEmbeddingService
from app.rag.vector_store import search_similar_chunks


class SemanticRetriever:
    """Retrieve relevant document chunks using semantic search."""

    def __init__(self) -> None:
        self.embedding_service = OpenAIEmbeddingService()

    def search(
        self,
        query: str,
        user_id: UUID,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate a query embedding and search the user's documents."""

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        query_embedding = self.embedding_service.embed_query(query)

        return search_similar_chunks(
            query_embedding=query_embedding,
            user_id=user_id,
            top_k=top_k or settings.top_k,
            filters=filters,
        )
