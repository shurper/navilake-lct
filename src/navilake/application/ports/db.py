from __future__ import annotations

from typing import Any, Protocol, Sequence


class SQLQueryExecutor(Protocol):
    """Port for executing SQL statements against an external data source."""

    def execute(self, sql: str) -> Sequence[tuple[Any, ...]]: ...


__all__ = ["SQLQueryExecutor"]
