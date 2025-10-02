from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, SupportsInt
from uuid import UUID


def _ensure_non_empty(value: str, *, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        msg = f"{field_name} must be a non-empty string"
        raise ValueError(msg)
    return normalized


@dataclass(frozen=True, slots=True)
class DDLStatement:
    """Represents a single DDL statement for optimization."""

    statement: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "statement", _ensure_non_empty(self.statement, field_name="statement")
        )

    def to_dict(self) -> dict[str, str]:
        return {"statement": self.statement}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "DDLStatement":
        return cls(statement=str(raw["statement"]))


@dataclass(frozen=True, slots=True)
class QueryWorkloadItem:
    """Captures a single query that participates in the optimization task."""

    query_id: UUID
    query: str
    run_quantity: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "query", _ensure_non_empty(self.query, field_name="query"))
        if self.run_quantity <= 0:
            msg = "run_quantity must be a positive integer"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, str | int]:
        return {
            "queryid": str(self.query_id),
            "query": self.query,
            "runquantity": self.run_quantity,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "QueryWorkloadItem":
        return cls(
            query_id=UUID(str(raw["queryid"])),
            query=str(raw["query"]),
            run_quantity=_ensure_int(raw.get("runquantity"), field_name="runquantity"),
        )


@dataclass(frozen=True, slots=True)
class TaskPayload:
    """Domain representation of the payload stored with an optimization task."""

    url: str
    ddl: tuple[DDLStatement, ...]
    queries: tuple[QueryWorkloadItem, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "url", _ensure_non_empty(self.url, field_name="url"))
        if not self.url.startswith("jdbc:"):
            msg = "url must start with 'jdbc:'"
            raise ValueError(msg)
        if not self.ddl:
            msg = "ddl must contain at least one statement"
            raise ValueError(msg)
        if not self.queries:
            msg = "queries must contain at least one query"
            raise ValueError(msg)
        ids = [item.query_id for item in self.queries]
        if len(ids) != len(set(ids)):
            msg = "queries must contain unique query_id values"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, object]:
        return {
            "url": self.url,
            "ddl": [stmt.to_dict() for stmt in self.ddl],
            "queries": [item.to_dict() for item in self.queries],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "TaskPayload":
        ddl_items = tuple(
            DDLStatement.from_dict(stmt)
            for stmt in cls._ensure_iterable(raw.get("ddl"), field="ddl")
        )
        query_items = tuple(
            QueryWorkloadItem.from_dict(entry)
            for entry in cls._ensure_iterable(raw.get("queries"), field="queries")
        )
        return cls(url=str(raw["url"]), ddl=ddl_items, queries=query_items)

    @staticmethod
    def _ensure_iterable(value: object, *, field: str) -> Iterable[Mapping[str, object]]:
        if not isinstance(value, Iterable):
            msg = f"{field} must be an iterable"
            raise ValueError(msg)
        items: list[Mapping[str, object]] = []
        for item in value:
            if not isinstance(item, Mapping):
                msg = f"{field} items must be mappings"
                raise ValueError(msg)
            items.append(item)
        return items


def _ensure_int(value: object | None, *, field_name: str) -> int:
    if value is None:
        msg = f"{field_name} field is required"
        raise ValueError(msg)
    if isinstance(value, bool):
        msg = f"{field_name} must be an integer"
        raise ValueError(msg)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            msg = f"{field_name} must be an integer"
            raise ValueError(msg)
        try:
            return int(stripped)
        except ValueError as exc:  # pragma: no cover - defensive
            msg = f"{field_name} must be an integer"
            raise ValueError(msg) from exc
    if isinstance(value, SupportsInt):
        try:
            return int(value)
        except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
            msg = f"{field_name} must be an integer"
            raise ValueError(msg) from exc
    msg = f"{field_name} must be an integer"
    raise ValueError(msg)
