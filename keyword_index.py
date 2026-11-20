"""
BM25 keyword search index for Cognis.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from rank_bm25 import BM25Okapi

_TOKEN_PATTERN = re.compile(r"(?u)[^\W_]+(?:[-_/][^\W_]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens while preserving identifiers such as E-1043."""
    if not isinstance(text, str):
        text = str(text or "")
    return [token.lower() for token in _TOKEN_PATTERN.findall(text)]


def _get_text(document: Any) -> str:
    if isinstance(document, str):
        return document
    if isinstance(document, dict):
        for key in ("page_content", "text", "content"):
            if isinstance(document.get(key), str):
                return document[key]
        return ""
    for attribute in ("page_content", "text", "content"):
        value = getattr(document, attribute, None)
        if isinstance(value, str):
            return value
    return ""


def _get_metadata(document: Any) -> dict:
    metadata = document.get("metadata", {}) if isinstance(document, dict) else getattr(document, "metadata", {})
    return metadata if isinstance(metadata, dict) else {}


def _matches_filter(actual: Any, expected: Any) -> bool:
    actual_text = str(actual).casefold()
    if isinstance(expected, dict):
        for operator, value in expected.items():
            expected_text = str(value).casefold()
            if operator == "$eq" and actual_text != expected_text:
                return False
            if operator == "$gte" and actual_text < expected_text:
                return False
            if operator == "$gt" and actual_text <= expected_text:
                return False
            if operator == "$lte" and actual_text > expected_text:
                return False
            if operator == "$lt" and actual_text >= expected_text:
                return False
        return True
    return actual_text == str(expected).casefold()


class KeywordIndex:
    """In-memory BM25 index over document chunks."""

    def __init__(self, documents: Optional[Iterable[Any]] = None) -> None:
        self.documents: list[Any] = []
        self.texts: list[str] = []
        self.tokenized_corpus: list[list[str]] = []
        self._bm25: Optional[BM25Okapi] = None
        if documents is not None:
            self.build(documents)

    @property
    def is_empty(self) -> bool:
        return self._bm25 is None or not self.documents

    def build(self, documents: Iterable[Any]) -> None:
        """Replace the index with the supplied chunks."""
        valid_documents, valid_texts, tokenized_corpus = [], [], []
        for document in documents:
            text = _get_text(document)
            tokens = tokenize(text)
            if tokens:
                valid_documents.append(document)
                valid_texts.append(text)
                tokenized_corpus.append(tokens)
        self.documents = valid_documents
        self.texts = valid_texts
        self.tokenized_corpus = tokenized_corpus
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def search(
        self,
        query: str,
        k: int = 5,
        sources: Optional[set[str]] = None,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Return up to k chunks ranked by descending BM25 score."""
        if self.is_empty or k <= 0 or sources == set():
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        assert self._bm25 is not None
        scores = self._bm25.get_scores(query_tokens)
        indices = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
        if sources is not None:
            indices = [
                i for i in indices
                if str(_get_metadata(self.documents[i]).get("source", "")) in sources
            ]
        if filters:
            indices = [
                i for i in indices
                if all(
                    _matches_filter(_get_metadata(self.documents[i]).get(field, ""), value)
                    for field, value in filters.items()
                )
            ]
        return [
            {
                "document": self.documents[i],
                "text": self.texts[i],
                "metadata": _get_metadata(self.documents[i]),
                "score": float(scores[i]),
            }
            for i in indices[: min(k, len(indices))]
        ]


def build_keyword_index(documents: Iterable[Any]) -> KeywordIndex:
    return KeywordIndex(documents)


def search_keyword_index(
    index: KeywordIndex,
    query: str,
    k: int = 5,
    sources: Optional[set[str]] = None,
    filters: Optional[dict[str, str]] = None,
) -> list[dict[str, Any]]:
    return index.search(query, k=k, sources=sources, filters=filters)
