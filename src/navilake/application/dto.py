from __future__ import annotations

from typing import Iterable
from uuid import UUID

from pydantic import BaseModel, Field, PositiveInt, PrivateAttr, field_validator, model_validator

from navilake.domain.services import (
    CatalogSchema,
    CatalogSchemaDetectionError,
    discover_catalog_schema,
)


class DDLStatement(BaseModel):
    statement: str = Field(min_length=1)

    def normalized(self) -> str:
        return self.statement.strip()


class QueryWorkloadItem(BaseModel):
    queryid: UUID
    query: str = Field(min_length=1)
    runquantity: PositiveInt = Field(description="Количество выполнений запроса за период")

    def normalized(self) -> str:
        return self.query.strip()


class OptimizationInput(BaseModel):
    url: str
    ddl: list[DDLStatement]
    queries: list[QueryWorkloadItem]
    _catalog_schema: CatalogSchema | None = PrivateAttr(default=None)

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        if not value or not value.strip():
            msg = "url field is required"
            raise ValueError(msg)
        if not value.startswith("jdbc:"):
            msg = "url must start with 'jdbc:'"
            raise ValueError(msg)
        return value

    @field_validator("ddl", mode="after")
    @classmethod
    def _ensure_non_empty(cls, value: Iterable[DDLStatement]) -> list[DDLStatement]:
        items = list(value)
        if not items:
            msg = "ddl must contain at least one statement"
            raise ValueError(msg)
        return items

    @field_validator("queries", mode="after")
    @classmethod
    def _ensure_queries(cls, value: Iterable[QueryWorkloadItem]) -> list[QueryWorkloadItem]:
        items = list(value)
        if not items:
            msg = "queries must contain at least one query"
            raise ValueError(msg)
        ids = [item.queryid for item in items]
        if len(ids) != len(set(ids)):
            msg = "queries must contain unique queryid values"
            raise ValueError(msg)
        return items

    @model_validator(mode="after")
    def _ensure_catalog_schema(self) -> "OptimizationInput":
        statements = [stmt.normalized() for stmt in self.ddl]
        try:
            self._catalog_schema = discover_catalog_schema(statements)
        except CatalogSchemaDetectionError as exc:
            msg = "ddl statements must reference catalog and schema explicitly"
            raise ValueError(msg) from exc
        return self

    @property
    def catalog_schema(self) -> CatalogSchema:
        if self._catalog_schema is None:
            statements = [stmt.normalized() for stmt in self.ddl]
            self._catalog_schema = discover_catalog_schema(statements)
        return self._catalog_schema


class OutputStatement(BaseModel):
    statement: str = Field(min_length=1)


class OutputQuery(BaseModel):
    queryid: str = Field(min_length=1)
    query: str = Field(min_length=1)


class OptimizationOutput(BaseModel):
    ddl: list[OutputStatement] = Field(default_factory=list)
    migrations: list[OutputStatement] = Field(default_factory=list)
    queries: list[OutputQuery] = Field(default_factory=list)

    def ensure_create_schema_first(self) -> None:
        if not self.ddl:
            msg = "LLM response must contain at least one DDL statement"
            raise ValueError(msg)
        first_statement = self.ddl[0].statement.strip().lower()
        if not first_statement.startswith("create schema"):
            msg = "The first DDL statement must create a schema"
            raise ValueError(msg)

    def ensure_query_ids_preserved(self, original_ids: set[str]) -> None:
        response_ids = {item.queryid for item in self.queries}
        if not response_ids.issubset(original_ids):
            missing = ", ".join(sorted(response_ids - original_ids))
            msg = f"LLM response contains unexpected query ids: {missing}"
            raise ValueError(msg)
