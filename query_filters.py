"""Extract structured retrieval filters from natural-language questions."""
import re


_FILTER_PATTERN = re.compile(
    r"\b(?P<field>plant|floor|asset\s*type|department|machine|document\s*type|date)\s*(?:is|=|:)?\s*"
    r"(?P<value>[^,;.!?\n]+)",
    re.IGNORECASE,
)
_ASSET_TYPE_PATTERN = re.compile(
    r"\b((?:cooling|water|air|hydraulic|centrifugal|diesel|electric)\s+"
    r"(?:pump|motor|compressor|boiler|fan|valve|transformer)|"
    r"(?:pump|motor|compressor|boiler|fan|valve|transformer))\b",
    re.IGNORECASE,
)
_ORDINAL_FLOORS = {
    "first": "1", "second": "2", "third": "3", "fourth": "4",
    "fifth": "5", "sixth": "6", "seventh": "7", "eighth": "8",
    "ninth": "9", "tenth": "10",
}


def _normalize_value(value: str) -> str:
    value = re.sub(r"\s+", " ", value).strip(" \t:-")
    return value


def extract_filters(question: str) -> dict[str, str]:
    """Extract supported metadata filters when explicitly stated.

    Examples:
        ``Cooling pump maintenance at Plant A, Floor 2`` ->
        ``{"plant": "A", "floor": "2"}``
        ``plant: North, asset type: cooling pump`` ->
        ``{"plant": "North", "asset_type": "cooling pump"}``
    """
    if not question or not question.strip():
        return {}

    filters: dict[str, str] = {}
    for match in _FILTER_PATTERN.finditer(question):
        field = re.sub(r"\s+", "_", match.group("field").lower())
        value = _normalize_value(match.group("value"))
        if value:
            filters[field] = value

    # Support the common wording "at Plant A" where no separator follows
    # the plant identifier before the next comma or location phrase.
    if "plant" not in filters:
        match = re.search(
            r"\bat\s+plant\s+([A-Za-z0-9][A-Za-z0-9 _-]*?)(?=\s*,|\s+floor\b|\s+asset\b|$)",
            question,
            re.IGNORECASE,
        )
        if match:
            filters["plant"] = _normalize_value(match.group(1))

    if "floor" in filters:
        filters["floor"] = _ORDINAL_FLOORS.get(
            filters["floor"].lower().removesuffix(" floor"),
            filters["floor"],
        )
    else:
        match = re.search(
            r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+floor\b",
            question,
            re.IGNORECASE,
        )
        if match:
            filters["floor"] = _ORDINAL_FLOORS[match.group(1).lower()]

    if "asset_type" not in filters:
        match = _ASSET_TYPE_PATTERN.search(question)
        if match:
            filters["asset_type"] = _normalize_value(match.group(1))

    for field in ("department", "machine", "document_type", "date"):
        if field in filters:
            filters[field] = _normalize_value(filters[field])

    return filters


def metadata_filters(text: str) -> dict[str, str]:
    """Extract metadata values from a document page or chunk."""
    filters = extract_filters(text)

    # Document headings commonly use concise labels such as "Plant A". Use
    # the identifier immediately after the label instead of the broader
    # question-oriented fallback, which may consume the rest of a sentence.
    plant_match = re.search(
        r"\bplant\s*(?:is|=|:)?\s*([A-Za-z0-9][A-Za-z0-9_-]*)\b",
        text,
        re.IGNORECASE,
    )
    if plant_match:
        filters["plant"] = _normalize_value(plant_match.group(1))

    floor_match = re.search(
        r"\bfloor\s*(?:is|=|:)?\s*(\d+)\b",
        text,
        re.IGNORECASE,
    )
    if floor_match:
        filters["floor"] = floor_match.group(1)
    elif "floor" in filters and not filters["floor"].isdigit():
        normalized_floor = _ORDINAL_FLOORS.get(filters["floor"].lower())
        if normalized_floor:
            filters["floor"] = normalized_floor
        else:
            filters.pop("floor")

    labeled_patterns = {
        "department": r"\bdepartment\s*(?:is|=|:)?\s*([^,;.!?\n|]+)",
        "machine": r"\bmachine\s*(?:is|=|:)?\s*([^,;.!?\n|]+)",
        "document_type": r"\bdocument\s*type\s*(?:is|=|:)?\s*([^,;.!?\n|]+)",
        "date": r"\bdate\s*(?:is|=|:)?\s*([^,;.!?\n|]+)",
    }
    for field, pattern in labeled_patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            filters[field] = _normalize_value(match.group(1))

    return filters
