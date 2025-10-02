from __future__ import annotations

import sqlglot
from sqlglot import exp


def normalize_sql(sql: str) -> str:
    """
    Нормализует SQL-запрос с помощью sqlglot.
    Возвращает первый вариант в читаемом виде.
    """
    out: list[str] = sqlglot.transpile(sql, pretty=True)  # pyright: ignore[reportUnknownMemberType]
    return out[0]


def extract_sources(sql: str) -> list[str]:
    """
    Извлекает имена таблиц из SQL-запроса.
    """
    tree: exp.Expression = sqlglot.parse_one(sql)  # pyright: ignore[reportUnknownMemberType]
    tables: set[str] = set()
    for node in tree.find_all(exp.Table):
        tables.add(node.sql())  # pyright: ignore[reportUnknownMemberType]
    return sorted(tables)
