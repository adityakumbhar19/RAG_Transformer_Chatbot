
from __future__ import annotations

import re

from app.core.config import settings


def expand_query(
    question: str,
    count: int | None = None,
) -> list[str]:
    """
    Generate alternative search queries.

    Deterministic mode works without an LLM API call.
    LLM mode will be integrated separately.
    """

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    max_queries = count or settings.query_expansion_count

    if max_queries <= 0:
        return [question]

    mode = settings.query_expansion_mode.lower()

    if mode == "deterministic":
        return _deterministic_expansion(question, max_queries)

    if mode == "llm":
        raise NotImplementedError(
            "LLM-based query expansion will be integrated "
            "with the configured language model."
        )

    raise ValueError(f"Unsupported query expansion mode: {mode}")


def _deterministic_expansion(
    question: str,
    count: int,
) -> list[str]:
    """Generate basic alternative query formulations."""

    candidates = [
        question,
        f"Details about {question}",
        f"Information related to {question}",
        f"Explain {question}",
        f"Technical information about {question}",
    ]

    # Normalize whitespace and remove duplicate queries.
    unique_queries = []
    seen = set()

    for candidate in candidates:
        normalized = re.sub(r"\s+", " ", candidate).strip()
        key = normalized.casefold()

        if key not in seen:
            seen.add(key)
            unique_queries.append(normalized)

    return unique_queries[:count + 1]
