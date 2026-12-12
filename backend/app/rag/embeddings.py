
from functools import lru_cache

from openai import OpenAI

from app.core.config import settings


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    """Create and reuse the OpenAI client."""

    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing from the root .env file."
        )

    return OpenAI(api_key=settings.openai_api_key)


class OpenAIEmbeddingService:
    """Generate document and query embeddings using OpenAI."""

    def __init__(self) -> None:
        if settings.embedding_provider != "openai":
            raise ValueError(
                "This embedding service requires "
                "EMBEDDING_PROVIDER=openai."
            )

        if settings.embedding_batch_size <= 0:
            raise ValueError("Embedding batch size must be positive.")

        self.model = settings.openai_embedding_model
        self.batch_size = settings.embedding_batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple document chunks."""

        if not texts:
            return []

        client = get_openai_client()
        all_embeddings: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]

            response = client.embeddings.create(
                model=self.model,
                input=batch,
            )

            ordered_data = sorted(
                response.data,
                key=lambda item: item.index,
            )

            all_embeddings.extend(
                item.embedding for item in ordered_data
            )

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a user's search query."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        return self.embed_texts([query])[0]
