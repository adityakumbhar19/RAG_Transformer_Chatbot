
from __future__ import annotations

import logging
from threading import RLock
from typing import Any
from uuid import UUID

# from sentence_transformers import CrossEncoder

from app.core.config import settings
from app.rag.embeddings import OpenAIEmbeddingService
from app.rag.ingestion import keyword_index
from app.rag.vector_store import (
    get_all_chunks,
    search_similar_chunks,
)

logger = logging.getLogger(__name__)

RRF_K = 60

_reranker = None
_reranker_lock = RLock()
_index_build_lock = RLock()


def get_reranker():
    """Load and cache the CrossEncoder model only when required."""

    global _reranker

    if not settings.rerank_enabled:
        return None

    with _reranker_lock:
        if _reranker is None:
            from sentence_transformers import CrossEncoder

            logger.info(
                "Loading CrossEncoder: %s",
                settings.rerank_model,
            )

            _reranker = CrossEncoder(
                settings.rerank_model,
                device="cpu",
            )

    return _reranker


def ensure_keyword_index(user_id: UUID) -> None:
    """Rebuild a user's BM25 index when it is not available."""

    user_key = str(user_id)

    if keyword_index.has_user_index(user_key):
        return

    with _index_build_lock:
        if keyword_index.has_user_index(user_key):
            return

        chunks = get_all_chunks(user_id=user_id)

        keyword_index.build(
            user_id=user_key,
            documents=chunks,
        )

        logger.info(
            "Built BM25 index for user %s with %d chunks",
            user_key,
            len(chunks),
        )


def _chunk_key(hit: dict[str, Any]) -> str:
    """Generate a stable identifier for a retrieved chunk."""

    metadata = hit.get("metadata", {})

    document_id = metadata.get("document_id")
    page = metadata.get("page")
    chunk_index = metadata.get("chunk_index")

    if document_id is not None:
        return f"{document_id}:p{page}:c{chunk_index}"

    return hit["text"]


def reciprocal_rank_fusion(
    result_lists: list[list[dict[str, Any]]],
    k: int = RRF_K,
) -> list[dict[str, Any]]:
    """Combine ranked result lists using Reciprocal Rank Fusion."""

    fused: dict[str, dict[str, Any]] = {}

    for results in result_lists:
        seen_in_list = set()

        for rank, hit in enumerate(results, start=1):
            key = _chunk_key(hit)

            if key in seen_in_list:
                continue

            seen_in_list.add(key)

            if key not in fused:
                fused[key] = {
                    **hit,
                    "rrf_score": 0.0,
                    "retrieval_sources": [],
                }

            fused[key]["rrf_score"] += 1.0 / (k + rank)

            for method in hit.get("retrieval_sources", []):
                if method not in fused[key]["retrieval_sources"]:
                    fused[key]["retrieval_sources"].append(method)

    return sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )


def rerank_results(
    query: str,
    hits: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Rerank retrieved candidates using CrossEncoder."""

    if not hits:
        return []

    reranker = get_reranker()

    if reranker is None:
        return hits[:top_k]

    pairs = [
        (query, hit["text"])
        for hit in hits
    ]

    scores = reranker.predict(pairs)

    for hit, score in zip(hits, scores):
        hit["rerank_score"] = float(score)

    return sorted(
        hits,
        key=lambda item: item["rerank_score"],
        reverse=True,
    )[:top_k]


class HybridRetriever:
    """Combine vector retrieval, BM25, RRF and CrossEncoder."""

    def __init__(self) -> None:
        self.embedding_service = OpenAIEmbeddingService()

    def search(
        self,
        query: str,
        user_id: UUID,
        top_k: int | None = None,
        sources: set[str] | None = None,
        filters: dict[str, Any] | None = None,
        methods: set[str] | None = None,
    ) -> list[dict[str, Any]]:

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not user_id:
            raise ValueError("user_id is required.")

        final_k = top_k or settings.top_k
        candidate_k = max(
            settings.retrieve_candidates,
            final_k,
        )

        selected_methods = methods or {
            "BM25",
            "RRF",
            "CrossEncoder",
        }

        unknown_methods = selected_methods - {
            "BM25",
            "Vector",
            "RRF",
            "CrossEncoder",
        }

        if unknown_methods:
            raise ValueError(
                f"Unsupported retrieval methods: {unknown_methods}"
            )

        # Always ensure the user's BM25 index exists.
        ensure_keyword_index(user_id)

        # Generate query embedding only when vector retrieval is needed.
        vector_results = []

        if "Vector" in selected_methods or "RRF" in selected_methods:
            query_embedding = self.embedding_service.embed_query(query)

            vector_results = search_similar_chunks(
                query_embedding=query_embedding,
                user_id=user_id,
                top_k=candidate_k,
                filters=filters,
                sources=sources,
            )

        # BM25 retrieval.
        bm25_results = []

        if "BM25" in selected_methods or "RRF" in selected_methods:
            bm25_results = keyword_index.search(
                user_id=str(user_id),
                query=query,
                k=candidate_k,
                sources=sources,
                filters=filters,
            )

            for hit in bm25_results:
                hit["retrieval_sources"] = ["BM25"]

        # Select or combine retrieval results.
        if "RRF" in selected_methods:
            candidates = reciprocal_rank_fusion(
                [vector_results, bm25_results],
            )

        elif "BM25" in selected_methods:
            candidates = bm25_results

        else:
            candidates = vector_results

        # Apply CrossEncoder reranking.
        if (
            "CrossEncoder" in selected_methods
            and settings.rerank_enabled
        ):
            return rerank_results(
                query=query,
                hits=candidates,
                top_k=final_k,
            )

        return candidates[:final_k]
