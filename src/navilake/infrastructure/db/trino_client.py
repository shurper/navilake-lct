from __future__ import annotations

from typing import Any, Callable

import trino
from tenacity import retry, stop_after_attempt, wait_fixed

from ...application.ports.db import SQLQueryExecutor
from ...core.config import Settings
from .protocols import ConnectionProto


def connect_trino(*, host: str, port: int, user: str, catalog: str, schema: str) -> ConnectionProto:
    """Wrapper with explicit return type for Pylance/mypy"""
    return trino.dbapi.connect(  # type: ignore[no-any-return]
        host=host,
        port=port,
        user=user,
        catalog=catalog,
        schema=schema,
    )


class TrinoClient(SQLQueryExecutor):
    def __init__(
        self,
        *,
        host: str,
        port: int,
        user: str,
        catalog: str,
        schema: str,
        connector: Callable[..., ConnectionProto] = connect_trino,
    ) -> None:
        self._host = host
        self._port = port
        self._user = user
        self._catalog = catalog
        self._schema = schema
        self._connector = connector

    @classmethod
    def from_settings(cls, settings: Settings) -> "TrinoClient":
        return cls(
            host=settings.trino_host,
            port=settings.trino_port,
            user=settings.trino_user,
            catalog=settings.trino_catalog,
            schema=settings.trino_schema,
        )

    def connect(self) -> ConnectionProto:
        return self._connector(
            host=self._host,
            port=self._port,
            user=self._user,
            catalog=self._catalog,
            schema=self._schema,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
    def execute(self, sql: str) -> list[tuple[Any, ...]]:
        with self.connect() as conn:
            cur = conn.cursor()
            cur.execute(sql)
            rows = cur.fetchall()
            return rows
