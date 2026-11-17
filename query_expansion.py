"""Lightweight query expansion for industrial and document questions."""
from __future__ import annotations

import re

import config

_SYNONYMS = {
    "maintenance": ("service", "inspection", " upkeep"),
    "failure": ("fault", "breakdown", "malfunction"),
    "repair": ("fix", "corrective maintenance"),
    "temperature": ("thermal", "heat"),
    "pressure": ("compressive pressure", "operating pressure"),
    "manual": ("procedure", "guide", "instruction"),
}


def expand_query(question: str) -> list[str]:
    """Return unique query variants while keeping the original first."""
    original = " ".join((question or "").split()).strip()
    if not original:
        return []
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
