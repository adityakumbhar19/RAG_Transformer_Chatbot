
from __future__ import annotations

import re
from threading import RLock
from typing import Any, Iterable, Optional

from rank_bm25 import BM25Okapi


_TOKEN_PATTERN = re.compile(r"(?u)[^\W_]+(?:[-_/][^\W_]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens while preserving identifiers such as E-1043."""
    if not isinstance(text, str):
        text = str(text or "")

    return [
        token.lower()
        for token in _TOKEN_PATTERN.findall(text)
    ]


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
    metadata = (
        document.get("metadata", {})
        if isinstance(document, dict)
        else getattr(document, "metadata", {})
    )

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

    def __init__(
        self,
        documents: Optional[Iterable[Any]] = None,
    ) -> None:
        self.documents: list[Any] = []
        self.texts: list[str] = []
        self.tokenized_corpus: list[list[str]] = []
        self._bm25: Optional[BM25Okapi] = None
        self._lock = RLock()

        if documents is not None:
            self.build(documents)

    @property
    def is_empty(self) -> bool:
        return self._bm25 is None or not self.documents

    def build(self, documents: Iterable[Any]) -> None:
        """Replace the index with the supplied chunks."""

        valid_documents = []
        valid_texts = []
        tokenized_corpus = []

        for document in documents:
            text = _get_text(document)
            tokens = tokenize(text)

            if tokens:
                valid_documents.append(document)
                valid_texts.append(text)
                tokenized_corpus.append(tokens)

        with self._lock:
            self.documents = valid_documents
            self.texts = valid_texts
            self.tokenized_corpus = tokenized_corpus
            self._bm25 = (
                BM25Okapi(tokenized_corpus)
                if tokenized_corpus
                else None
            )

    def remove_document(
        self,
        document_id: str,
        user_id: str,
    ) -> None:
        """Remove all chunks belonging to a specific user's document."""

        with self._lock:
            remaining_documents = [
                document
                for document in self.documents
                if not (
                    str(_get_metadata(document).get("document_id", ""))
                    == str(document_id)
                    and str(_get_metadata(document).get("user_id", ""))
                    == str(user_id)
                )
            ]

        self.build(remaining_documents)

    def search(
        self,
        query: str,
        k: int = 5,
        sources: Optional[set[str]] = None,
        filters: Optional[dict[str, Any]] = None,
        user_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Return up to k chunks ranked by descending BM25 score."""

        if k <= 0 or sources == set():
            return []

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        with self._lock:
            if self.is_empty:
                return []

            assert self._bm25 is not None

            scores = self._bm25.get_scores(query_tokens)

            indices = sorted(
                range(len(scores)),
                key=lambda index: (-float(scores[index]), index),
            )

            if user_id is not None:
                indices = [
                    index
                    for index in indices
                    if str(
                        _get_metadata(
                            self.documents[index]
                        ).get("user_id", "")
                    ) == str(user_id)
                ]

            if sources is not None:
                indices = [
                    index
                    for index in indices
                    if str(
                        _get_metadata(
                            self.documents[index]
                        ).get("source", "")
                    ) in sources
                ]

            if filters:
                indices = [
                    index
                    for index in indices
                    if all(
                        _matches_filter(
                            _get_metadata(
                                self.documents[index]
                            ).get(field, ""),
                            value,
                        )
                        for field, value in filters.items()
                    )
                ]

            return [
                {
                    "document": self.documents[index],
                    "text": self.texts[index],
                    "metadata": _get_metadata(
                        self.documents[index]
                    ),
                    "score": float(scores[index]),
                }
                for index in indices[:k]
            ]


def build_keyword_index(
    documents: Iterable[Any],
) -> KeywordIndex:
    return KeywordIndex(documents)


def search_keyword_index(
    index: KeywordIndex,
    query: str,
    k: int = 5,
    sources: Optional[set[str]] = None,
    filters: Optional[dict[str, Any]] = None,
    user_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    return index.search(
        query=query,
        k=k,
        sources=sources,
        filters=filters,
        user_id=user_id,
    )


class UserScopedKeywordIndex:
    """
    Manages independent BM25 indexes for individual users.

    Each user's documents are indexed separately, preventing
    cross-user search results and index overwrites.
    """

    def __init__(self) -> None:
        self._indexes: dict[str, KeywordIndex] = {}
        self._lock = RLock()

    def build(
        self,
        user_id: str,
        documents: Iterable[Any],
    ) -> None:
        """Build or replace the BM25 index for one user."""

        if not user_id:
            raise ValueError("user_id is required to build a keyword index.")

        user_key = str(user_id)
        user_index = KeywordIndex(documents)

        with self._lock:
            self._indexes[user_key] = user_index
    
    def has_user_index(self, user_id: str) -> bool:
        """Check whether a user's BM25 index has been built."""

        with self._lock:
            return str(user_id) in self._indexes
        
    def search(
        self,
        user_id: str,
        query: str,
        k: int = 5,
        sources: Optional[set[str]] = None,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Search only within the specified user's index."""

        if not user_id:
            raise ValueError("user_id is required for keyword search.")

        with self._lock:
            user_index = self._indexes.get(str(user_id))

        if user_index is None:
            return []

        return user_index.search(
            query=query,
            k=k,
            sources=sources,
            filters=filters,
            user_id=str(user_id),
        )

    def remove_document(
        self,
        user_id: str,
        document_id: str,
    ) -> None:
        """Remove a document from only the specified user's index."""

        with self._lock:
            user_index = self._indexes.get(str(user_id))

        if user_index is not None:
            user_index.remove_document(
                document_id=document_id,
                user_id=str(user_id),
            )

    def remove_user(self, user_id: str) -> None:
        """Remove a user's entire in-memory index."""

        with self._lock:
            self._indexes.pop(str(user_id), None)

