"""Controlled, read-only tools for future agent workflows."""
from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import Any, Callable

import config


class ToolError(RuntimeError):
    pass


def run_with_timeout(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(function, *args, **kwargs)
        try:
            return future.result(timeout=config.TOOL_TIMEOUT_SECONDS)
        except TimeoutError as error:
            future.cancel()
            raise ToolError("Tool timed out") from error


def read_only_sqlite_query(path: str, query: str) -> list[tuple[Any, ...]]:
    if not query.lstrip().lower().startswith("select"):
        raise ToolError("Only SELECT queries are allowed")

    def _query():
        with sqlite3.connect(path) as connection:
            connection.execute("PRAGMA query_only = ON")
            return connection.execute(query).fetchall()

    return run_with_timeout(_query)


def invoke(name: str, *args: Any, **kwargs: Any) -> Any:
    """Invoke only explicitly registered tools; writes stay disabled by default."""
    registry = {"read_only_sqlite_query": read_only_sqlite_query}
    if name not in registry:
        raise ToolError(f"Unknown tool: {name}")
    if not config.ALLOW_WRITE_TOOLS and name.startswith(("write_", "delete_", "update_")):
        raise ToolError("Write tools are disabled")
    return registry[name](*args, **kwargs)
