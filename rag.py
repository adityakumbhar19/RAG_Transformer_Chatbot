"""CLI usage: python rag.py "your question" """
import sys
import threading
import config
from store import get_collection, embed_query

_tokenizer = None
_model = None
_reranker = None


def get_llm():
    """Loads the Hugging Face model once and reuses it (slow the first time)."""
    global _tokenizer, _model
    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"Loading {config.LLM_MODEL} (first time only, may take a minute)...")
        _tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL)
        if _tokenizer.pad_token_id is None:
            _tokenizer.pad_token = _tokenizer.eos_token
        _model = AutoModelForCausalLM.from_pretrained(
            config.LLM_MODEL,
            dtype=torch.float32,   # CPU-friendly (was torch_dtype, now deprecated)
            device_map="cpu",
        )
    return _tokenizer, _model


def get_reranker():
    """Loads the CrossEncoder once when reranking is enabled."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        print(f"Loading reranker {config.RERANK_MODEL} (first time only)...")
        _reranker = CrossEncoder(config.RERANK_MODEL, device="cpu")
    return _reranker


PROMPT = """Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the documents."
Cite sources like (file.pdf, p.3) after each claim.
For formulas and equations, copy the exact formula from the context. Do not
recalculate, reorder, or infer symbols or denominators. Render formulas in
Markdown math using $...$ and preserve every subscript and fraction.

Context:
{context}

Question: {question}"""

NO_RELEVANT_DOCUMENTS = (
    "I don't know based on the uploaded documents. "
    "This question does not appear to be related to them."
)


def retrieve(question: str, k: int = config.TOP_K) -> list[dict]:
    res = get_collection().query(query_embeddings=[embed_query(question)], n_results=k)
    return [
        {"text": d, "source": m["source"], "page": m["page"], "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(f"[{h['source']} p.{h['page']}]\n{h['text']}" for h in hits)
    return PROMPT.format(context=context, question=question)


def stream_answer(question: str, hits: list[dict]):
    """Yields text pieces as the local Hugging Face model generates them."""
    import torch
    from transformers import TextIteratorStreamer

    tokenizer, model = get_llm()
    messages = [{"role": "user", "content": build_prompt(question, hits)}]
    # return_dict=True gives a dict with input_ids/attention_mask, which is
    # the reliable way to call apply_chat_template across transformers versions.
    encoded = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=config.MAX_NEW_TOKENS,
        temperature=config.TEMPERATURE,
        do_sample=config.TEMPERATURE > 0,
        pad_token_id=tokenizer.pad_token_id,
        streamer=streamer,
    )
    thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()
    for piece in streamer:
        yield piece
    thread.join()


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or input("Question: ")
    hits = retrieve(q)

"""Hybrid retrieval for Cognis: ChromaDB vector search + BM25 + RRF.

CLI usage: python rag.py "your question"
"""
import sys
import threading

import config
from store import get_collection, embed_query
from keyword_index import KeywordIndex

_tokenizer = None
_model = None

# The keyword index is built lazily from the existing persistent ChromaDB data.
_keyword_index = None
_keyword_index_lock = threading.RLock()

# Reciprocal Rank Fusion constant.
_RRF_K = 60


def _metadata_where(filters: dict[str, str] | None) -> dict | None:
    if not filters:
        return None
    clauses = [{field: {"$eq": value}} for field, value in filters.items()]
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def get_llm():
    """Loads the Hugging Face model once and reuses it."""
    global _tokenizer, _model
    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(
            f"Loading {config.LLM_MODEL} "
            "(first time only, may take a minute)..."
        )
        _tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL)
        if _tokenizer.pad_token_id is None:
            _tokenizer.pad_token = _tokenizer.eos_token

        _model = AutoModelForCausalLM.from_pretrained(
            config.LLM_MODEL,
            dtype=torch.float32,
            device_map="cpu",
        )
    return _tokenizer, _model


PROMPT = """Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the documents."
Cite sources like (file.pdf, p.3) after each claim.

Context:
{context}

Question: {question}"""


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


def retrieve(
    question: str,
    k: int = config.TOP_K,
    methods: list[str] | set[str] | None = None,
    filters: dict[str, str] | None = None,
) -> list[dict]:
    """Retrieve chunks using the selected retrieval methods."""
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


def stream_answer(question: str, hits: list[dict]):
    """Yields text pieces as the local Hugging Face model generates them."""
    import torch
    from transformers import TextIteratorStreamer

    tokenizer, model = get_llm()
    messages = [{"role": "user", "content": build_prompt(question, hits)}]
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=config.MAX_NEW_TOKENS,
        temperature=config.TEMPERATURE,
        do_sample=config.TEMPERATURE > 0,
        pad_token_id=tokenizer.pad_token_id,
        streamer=streamer,
    )

    thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()
    for piece in streamer:
        yield piece
    thread.join()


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
