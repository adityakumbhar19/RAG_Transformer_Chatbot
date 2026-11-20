"""Extract structured retrieval filters from natural-language questions."""
import re
from typing import Any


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


def _date_filter(question: str) -> dict[str, dict[str, str]]:
    patterns = (
        (r"\bafter\s+(\d{4})(?:[-/]([0-9]{1,2})(?:[-/]([0-9]{1,2}))?)?", "$gte", True),
        (r"\b(?:since|from)\s+(\d{4})(?:[-/]([0-9]{1,2})(?:[-/]([0-9]{1,2}))?)?", "$gte", False),
        (r"\b(?:before|until|prior to)\s+(\d{4})(?:[-/]([0-9]{1,2})(?:[-/]([0-9]{1,2}))?)?", "$lt", False),
    )
    for pattern, operator, after_boundary in patterns:
        match = re.search(pattern, question, re.IGNORECASE)
        if match:
            year, month, day = match.groups()
            if after_boundary and month:
                operator = "$gt"
            if not month:
                if operator == "$lt":
                    value = f"{year}-01-01"
                else:
                    value = f"{int(year) + 1:04d}-01-01" if after_boundary else f"{year}-01-01"
            else:
                value = f"{year}-{int(month):02d}-{int(day or 1):02d}"
            return {"date": {operator: value}}

    range_match = re.search(r"\bbetween\s+(\d{4})\s+and\s+(\d{4})\b", question, re.IGNORECASE)
    if range_match:
        return {
            "date": {
                "$gte": f"{range_match.group(1)}-01-01",
                "$lt": f"{int(range_match.group(2)) + 1:04d}-01-01",
            }
        }
    return {}


def extract_filters(question: str) -> dict[str, Any]:
    """Extract supported metadata filters when explicitly stated.

    Examples:
        ``Cooling pump maintenance at Plant A, Floor 2`` ->
        ``{"plant": "A", "floor": "2"}``
        ``plant: North, asset type: cooling pump`` ->
        ``{"plant": "North", "asset_type": "cooling pump"}``
    """
    if not question or not question.strip():
        return {}

    filters: dict[str, Any] = _date_filter(question)
    for match in _FILTER_PATTERN.finditer(question):
        field = re.sub(r"\s+", "_", match.group("field").lower())
        value = _normalize_value(match.group("value"))
        if value and not (field == "date" and isinstance(filters.get("date"), dict)):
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

    for field in ("department", "machine", "document_type"):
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
