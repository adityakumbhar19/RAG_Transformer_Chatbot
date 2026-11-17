"""Read-only enterprise data connectors normalized to RAG records."""
from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class Record:
    source: str
    text: str
    metadata: dict[str, str]


class ReadOnlySQLConnector:
    """Read rows from a configured SQLite database using a fixed query."""

    def __init__(self, path: str, query: str, source: str = "sql") -> None:
        if not query.lstrip().lower().startswith("select"):
            raise ValueError("SQL connector only permits SELECT queries")
        self.path = path
        self.query = query
        self.source = source

    def fetch(self) -> list[Record]:
        with sqlite3.connect(self.path) as connection:
            connection.execute("PRAGMA query_only = ON")
            cursor = connection.execute(self.query)
            rows = cursor.fetchall()
            columns = [column[0] for column in cursor.description]
        return [
            Record(
                source=self.source,
                text=" | ".join(f"{name}: {value}" for name, value in zip(columns, row)),
                metadata={"source": self.source, "record_type": "sql"},
            )
            for row in rows
        ]


def records_from_rows(rows: Iterable[dict[str, Any]], source: str) -> list[Record]:
    """Normalize SAP/MES/API dictionaries without coupling the core RAG code to a vendor."""
    return [
        Record(
            source=source,
            text=" | ".join(f"{key}: {value}" for key, value in row.items()),
            metadata={"source": source, "record_type": "enterprise"},
        )
        for row in rows
    ]


def configured_sql_connector() -> ReadOnlySQLConnector | None:
    path = os.getenv("SQL_SOURCE_PATH", "")
    query = os.getenv("SQL_SOURCE_QUERY", "")
    if not path or not query:
        return None
    return ReadOnlySQLConnector(path, query)
