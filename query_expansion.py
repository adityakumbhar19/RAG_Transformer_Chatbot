"""Lightweight query expansion for industrial and document questions."""
from __future__ import annotations

import re

import config
from providers import get_provider

_SYNONYMS = {
    "maintenance": ("service", "inspection", " upkeep"),
    "failure": ("fault", "breakdown", "malfunction"),
    "repair": ("fix", "corrective maintenance"),
    "temperature": ("thermal", "heat"),
    "pressure": ("compressive pressure", "operating pressure"),
    "manual": ("procedure", "guide", "instruction"),
}


def _deterministic_expansion(original: str) -> list[str]:
    variants = [original]
    for match in re.finditer(r"\b[\w-]+\b", original.casefold()):
        replacements = _SYNONYMS.get(match.group(0), ())
        for replacement in replacements:
            start, end = match.span()
            variant = original[:start] + replacement.strip() + original[end:]
            if variant not in variants:
                variants.append(variant)
            if len(variants) >= config.QUERY_EXPANSION_COUNT:
                return variants
    return variants


def _llm_expansion(original: str) -> list[str]:
    prompt = (
        "Create concise search-query variations for the question below. "
        f"Return up to {max(1, config.QUERY_EXPANSION_COUNT - 1)} variations, "
        "one per line, with no numbering or explanations. Preserve technical "
        "identifiers, dates, and filter values.\n\nQuestion: " + original
    )
    try:
        generated = "".join(get_provider().stream(prompt))
    except Exception:
        return []
    variants = [original]
    for line in generated.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        if cleaned and cleaned.casefold() != original.casefold() and cleaned not in variants:
            variants.append(cleaned)
        if len(variants) >= config.QUERY_EXPANSION_COUNT:
            break
    return variants


def expand_query(question: str) -> list[str]:
    """Return the original question plus LLM-generated or fallback variants."""
    original = " ".join((question or "").split()).strip()
    if not original:
        return []
    if config.QUERY_EXPANSION_MODE == "llm":
        variants = _llm_expansion(original)
        if len(variants) > 1:
            return variants
    return _deterministic_expansion(original)
