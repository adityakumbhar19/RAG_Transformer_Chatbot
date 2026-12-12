
from openai import OpenAI

from app.core.config import settings


_client = None


def get_embedding_client() -> OpenAI:
    global _client

    if _client is None:
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not configured in the root .env file."
            )

        _client = OpenAI(
            api_key=settings.openai_api_key,
        )

    return _client


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of text chunks."""

    if not texts:
        return []

    client = get_embedding_client()
    batch_size = settings.embedding_batch_size

    vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        response = client.embeddings.create(
            model=settings.openai_embedding_model,
            input=batch,
        )

        # Preserve the original input order.
        ordered = sorted(response.data, key=lambda item: item.index)

        vectors.extend(
            item.embedding for item in ordered
        )

    return vectors


def embed_query(query: str) -> list[float]:
    """Generate an embedding for a single search query."""

    vectors = embed_texts([query])

    return vectors[0]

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
    """Generate embeddings using OpenAI's embedding API."""

    def __init__(self) -> None:
        if settings.embedding_provider != "openai":
            raise ValueError(
                "This embedding service requires EMBEDDING_PROVIDER=openai."
            )

        self.model = settings.openai_embedding_model
        self.batch_size = settings.embedding_batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple text chunks."""

        if not texts:
            return []

        client = get_openai_client()
        all_embeddings = []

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
        """Generate an embedding for a user query."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        client = get_openai_client()

        response = client.embeddings.create(
            model=self.model,
            input=query,
        )

        return response.data[0].embedding
