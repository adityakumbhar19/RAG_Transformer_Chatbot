"""Hybrid retrieval for Cognis: ChromaDB vector search + BM25 + RRF.

CLI usage: python rag.py "your question"
"""
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import config
from providers import get_provider
from query_expansion import expand_query
from store import get_collection, embed_query
from keyword_index import KeywordIndex

# The keyword index is built lazily from the existing persistent ChromaDB data.
_keyword_index = None
_keyword_index_lock = threading.RLock()

# Reciprocal Rank Fusion constant.
_RRF_K = 60

_reranker = None


def get_reranker():
    """Load the CrossEncoder once when reranking is enabled."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(config.RERANK_MODEL, device="cpu")
    return _reranker


def _metadata_where(filters: dict | None) -> dict | None:
    if not filters:
        return None
    clauses = [
        {field: value if isinstance(value, dict) else {"$eq": value}}
        for field, value in filters.items()
    ]
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


PROMPT = """Answer the question completely using ONLY the context below.
Use every relevant value, table row, formula, and worked-example step present
in the context. For calculation questions, show the inputs, formula,
substitution, intermediate steps, units, and final result. Do not stop after
an outline or introduction. If a required value is missing from the context,
say exactly which value is missing instead of inventing it.
Cite sources like (file.pdf, p.3) after each claim.

Context:
{context}

Question: {question}"""

CONTINUATION_PROMPT = """Continue the incomplete answer below using ONLY the context.
Do not repeat any text already written. Finish every remaining calculation step,
include the final result with units, and cite the source pages. If the context
does not contain a required value, state that clearly.

Question: {question}

Incomplete answer:
{partial}

Context:
{context}"""

NO_RELEVANT_DOCUMENTS = (
    "I don't know based on the uploaded documents. "
    "This question does not appear to be related to them."
)


def refresh_keyword_index() -> int:
    """Rebuild BM25 from all currently indexed ChromaDB chunks.

    Call after documents are added, replaced, or deleted.
    Returns the number of chunks indexed.
    """
    global _keyword_index

    with _keyword_index_lock:
        data = get_collection().get(include=["documents", "metadatas"])
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []

        records = [
            {
                "page_content": text,
                "metadata": metadata or {},
            }
            for text, metadata in zip(documents, metadatas)
            if text and text.strip()
        ]

        new_index = KeywordIndex(records)
        _keyword_index = new_index
        return len(records)


def _get_keyword_index() -> KeywordIndex:
    """Return the existing BM25 index, building it on first use."""
    global _keyword_index

    with _keyword_index_lock:
        if _keyword_index is None:
            refresh_keyword_index()
        return _keyword_index


def _chunk_key(text: str, metadata: dict) -> tuple:
    """Stable identity used to merge results from both retrieval methods."""
    return (
        str(metadata.get("source", "")),
        str(metadata.get("page", "")),
        text,
    )


def retrieve_vector_only(
    question: str,
    k: int = config.TOP_K,
    sources: list[str] | set[str] | None = None,
    filters: dict[str, str] | None = None,
) -> list[dict]:
    """Return the original Chroma-only results for before/after comparison."""
    if not question or not question.strip() or k <= 0:
        return []

    if sources == [] or sources == set():
        return []

    collection = get_collection()
    source_filter = {"source": {"$in": list(sources)}} if sources is not None else None
    metadata_where = _metadata_where(filters)
    where = {"$and": [source_filter, metadata_where]} if source_filter and metadata_where else source_filter or metadata_where
    total_chunks = (
        len(collection.get(where=where, include=["metadatas"])["metadatas"])
        if where else collection.count()
    )
    if total_chunks == 0:
        return []

    results = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=min(total_chunks, k),
        include=["documents", "metadatas", "distances"],
        where=where,
    )
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    return [
        {
            "text": text,
            "source": (metadata or {}).get("source", "unknown"),
            "page": (metadata or {}).get("page", "?"),
            "distance": float(distance),
            "semantic_score": 1.0 - float(distance),
        }
        for text, metadata, distance in zip(documents, metadatas, distances)
    ]


def _retrieve_single(
    question: str,
    k: int = config.TOP_K,
    methods: list[str] | set[str] | None = None,
    filters: dict[str, str] | None = None,
) -> list[dict]:
    """Retrieve chunks for one query using the selected retrieval methods."""
    if not question or not question.strip() or k <= 0:
        return []

    selected_methods = set(methods or {"BM25", "RRF", "CrossEncoder"})
    if not selected_methods:
        return []

    collection = get_collection()
    metadata_where = _metadata_where(filters)
    total_chunks = (
        len(collection.get(where=metadata_where, include=["metadatas"])["metadatas"])
        if metadata_where else collection.count()
    )
    if total_chunks == 0:
        return []

    # Retrieve more candidates than the final result count so RRF has
    # multiple candidates from each search method to compare.
    candidate_k = min(total_chunks, max(config.RETRIEVE_CANDIDATES, k))

    # Vector search is the candidate source for RRF and CrossEncoder. It is
    # also the fallback when neither method produces a standalone result.
    vector_results = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
        where=metadata_where,
    )

    vector_hits = []
    if vector_results.get("documents") and vector_results["documents"][0]:
        for text, metadata, distance in zip(
            vector_results["documents"][0],
            vector_results["metadatas"][0],
            vector_results["distances"][0],
        ):
            metadata = metadata or {}
            vector_hits.append({
                "text": text,
                "source": metadata.get("source", "unknown"),
                "page": metadata.get("page", "?"),
                "distance": float(distance),
                "semantic_score": 1.0 - float(distance),
            })

    # BM25 is independently selectable, and is also required by RRF.
    keyword_results = []
    if config.HYBRID_ENABLED and ({"BM25", "RRF"} & selected_methods):
        keyword_index = _get_keyword_index()
        keyword_results = keyword_index.search(
            question,
            k=candidate_k,
            filters=filters,
        )

    # A standalone BM25 selection returns its own ranking without vector or
    # RRF influence. Otherwise start from vector results and optionally fuse
    # them with BM25.
    if selected_methods == {"BM25"}:
        ranked = [
            {
                "text": result["text"],
                "source": (result.get("metadata") or {}).get("source", "unknown"),
                "page": (result.get("metadata") or {}).get("page", "?"),
                "distance": None,
                "keyword_score": result.get("score", 0.0),
                "relevance_score": 1.0 if result.get("score", 0.0) > 0 else 0.0,
                "retrieval_sources": {"bm25"},
            }
            for result in keyword_results
        ]
    else:
        # RRF combines both ranked lists. Without RRF, BM25 can still be the
        # candidate list for CrossEncoder, while vector search remains the
        # standalone candidate list for CrossEncoder-only mode.
        if "RRF" in selected_methods:
            fused = {}

            for rank, hit in enumerate(vector_hits, start=1):
                key = _chunk_key(hit["text"], hit)
                fused[key] = {
                    **hit,
                    "rrf_score": 1.0 / (_RRF_K + rank),
                    "retrieval_sources": {"vector"},
                    "relevance_score": hit["semantic_score"],
                }

            for rank, result in enumerate(keyword_results, start=1):
                text = result["text"]
                metadata = result.get("metadata") or {}
                key = _chunk_key(text, metadata)
                if key not in fused:
                    fused[key] = {
                        "text": text,
                        "source": metadata.get("source", "unknown"),
                        "page": metadata.get("page", "?"),
                        "distance": None,
                        "relevance_score": 0.0,
                        "rrf_score": 0.0,
                        "retrieval_sources": set(),
                    }
                fused[key]["rrf_score"] += 1.0 / (_RRF_K + rank)
                fused[key]["retrieval_sources"].add("bm25")

            ranked = sorted(fused.values(), key=lambda hit: hit["rrf_score"], reverse=True)
        elif "BM25" in selected_methods:
            ranked = [
                {
                    "text": result["text"],
                    "source": (result.get("metadata") or {}).get("source", "unknown"),
                    "page": (result.get("metadata") or {}).get("page", "?"),
                    "distance": None,
                    "keyword_score": result.get("score", 0.0),
                    "relevance_score": 1.0 if result.get("score", 0.0) > 0 else 0.0,
                    "retrieval_sources": {"bm25"},
                }
                for result in keyword_results
            ]
        else:
            ranked = [
                {**hit, "retrieval_sources": {"vector"}}
                for hit in vector_hits
            ]

    candidates = ranked[:candidate_k]
    if "CrossEncoder" in selected_methods and config.RERANK_ENABLED and candidates:
        reranker = get_reranker()
        pairs = [(question, candidate["text"]) for candidate in candidates]
        rerank_scores = reranker.predict(pairs)
        for candidate, score in zip(candidates, rerank_scores):
            candidate["rerank_score"] = float(score)
        ranked = sorted(
            candidates,
            key=lambda hit: hit["rerank_score"],
            reverse=True,
        )
    else:
        ranked = candidates

    # Keep the original hit fields expected by build_prompt and app.py.
    output = []
    for hit in ranked[:k]:
        item = dict(hit)
        item["retrieval_sources"] = sorted(item["retrieval_sources"])
        output.append(item)

    return output


def retrieve(
    question: str,
    k: int = config.TOP_K,
    methods: list[str] | set[str] | None = None,
    filters: dict[str, str] | None = None,
) -> list[dict]:
    """Expand a question, retrieve variants in parallel, and merge hits."""
    if not question or not question.strip() or k <= 0:
        return []

    queries = (
        expand_query(question)
        if config.QUERY_EXPANSION_ENABLED
        else [question]
    )
    queries = queries[: max(1, config.QUERY_EXPANSION_COUNT)]
    selected_methods = methods

    if len(queries) == 1:
        return _retrieve_single(queries[0], k=k, methods=selected_methods, filters=filters)

    with ThreadPoolExecutor(max_workers=min(config.MULTI_QUERY_WORKERS, len(queries))) as executor:
        futures = [
            executor.submit(
                _retrieve_single,
                query,
                k,
                selected_methods,
                filters,
            )
            for query in queries
        ]
        result_sets = [future.result() for future in futures]

    merged: dict[tuple, dict] = {}
    for result_set in result_sets:
        for rank, hit in enumerate(result_set, start=1):
            key = _chunk_key(hit["text"], hit)
            if key not in merged:
                merged[key] = dict(hit)
                merged[key]["retrieval_sources"] = set(hit.get("retrieval_sources", []))
                merged[key]["multi_query_score"] = 1.0 / rank
            else:
                merged[key]["retrieval_sources"].update(hit.get("retrieval_sources", []))
                merged[key]["multi_query_score"] += 1.0 / rank
                for score_name in ("relevance_score", "rerank_score", "semantic_score"):
                    if score_name in hit:
                        merged[key][score_name] = max(
                            merged[key].get(score_name, float("-inf")),
                            hit[score_name],
                        )

    ranked = sorted(
        merged.values(),
        key=lambda hit: (
            hit.get("rerank_score", hit.get("relevance_score", 0.0)),
            hit["multi_query_score"],
        ),
        reverse=True,
    )
    for hit in ranked:
        hit["retrieval_sources"] = sorted(hit["retrieval_sources"])
    return ranked[:k]


def is_relevant(hits: list[dict]) -> bool:
    """Return whether retrieval found enough semantic evidence to answer."""
    if not hits:
        return False
    best_score = max(hit.get("relevance_score", 0.0) for hit in hits)
    return best_score >= config.MIN_RELEVANCE_SCORE


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(
        f"[{h['source']} p.{h['page']}]\n{h['text']}"
        for h in hits
    )
    return PROMPT.format(context=context, question=question)


def build_continuation_prompt(question: str, hits: list[dict], partial: str) -> str:
    context = "\n\n".join(
        f"[{h['source']} p.{h['page']}]\n{h['text']}"
        for h in hits
    )
    return CONTINUATION_PROMPT.format(
        question=question,
        partial=partial,
        context=context,
    )


def needs_continuation(answer: str) -> bool:
    """Detect obvious generation cutoffs without rejecting concise final answers."""
    text = (answer or "").strip()
    if not text:
        return True
    return bool(
        text.endswith((":", "-", "—", ",", ";"))
        or text.casefold().endswith(("step 1", "step 2", "formula", "where"))
    )


def stream_answer(question: str, hits: list[dict]):
    """Yields text pieces as the local Hugging Face model generates them."""
    yield from get_provider().stream(build_prompt(question, hits))


def stream_continuation(question: str, hits: list[dict], partial: str):
    """Continue a response that visibly ended at an unfinished instruction."""
    yield from get_provider().stream(build_continuation_prompt(question, hits, partial))


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    hits = retrieve(question)

    if not hits:
        sys.exit("No documents ingested yet. Run: python ingest.py")

    print("\nHybrid retrieval results:")
    for i, hit in enumerate(hits, start=1):
        print(
            f"{i}. {hit['source']} p.{hit['page']} "
            f"| RRF={hit['rrf_score']:.5f} "
            f"| via={','.join(hit['retrieval_sources'])}"
        )
        print(f"   {hit['text'][:250]!r}")

    print("\nGenerating answer...\n")
    for piece in stream_answer(question, hits):
        print(piece, end="", flush=True)

    print("\n\nSources:")
    for hit in hits:
        print(f"  - {hit['source']} p.{hit['page']}")
