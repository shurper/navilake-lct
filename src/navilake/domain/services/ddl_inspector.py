from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


class CatalogSchemaDetectionError(ValueError):
    """Raised when catalog and schema cannot be inferred from DDL."""


@dataclass(frozen=True, slots=True)
class CatalogSchema:
    catalog: str
    schema: str


class _DDLTokens:
    _TARGET_PATTERN = re.compile(
        r"""
        ^\s*CREATE
        \s+(?:TABLE|VIEW|MATERIALIZED\s+VIEW|SCHEMA)
        \s+(?:IF\s+NOT\s+EXISTS\s+)?
        (?P<identifier>
            (?:
                "(?:[^"]|"")*"                 # double-quoted identifier
                |`[^`]+`                           # backtick-quoted identifier
                |\[[^\]]+\]                      # square-bracket identifier
                |[A-Za-z_][\w$]*                  # unquoted identifier
            )
            (?:\s*\.\s*
                (?:
                    "(?:[^"]|"")*"
                    |`[^`]+`
                    |\[[^\]]+\]
                    |[A-Za-z_][\w$]*
                )
            ){1,2}
        )
        """,
        re.IGNORECASE | re.VERBOSE,
    )

    @classmethod
    def extract_identifier(cls, statement: str) -> str | None:
        match = cls._TARGET_PATTERN.search(statement)
        if not match:
            return None
        return match.group("identifier")

    @staticmethod
    def split_identifier(identifier: str) -> list[tuple[str, bool]]:
        parts: list[tuple[str, bool]] = []
        buffer: list[str] = []
        in_quotes = False
        quote_char = ""
        quoted = False
        idx = 0
        length = len(identifier)
        while idx < length:
            ch = identifier[idx]
            if in_quotes:
                if (
                    quote_char == '"'
                    and ch == '"'
                    and idx + 1 < length
                    and identifier[idx + 1] == '"'
                ):
                    buffer.append('"')
                    idx += 2
                    continue
                if ch == quote_char:
                    in_quotes = False
                    idx += 1
                    continue
                buffer.append(ch)
                idx += 1
                continue
            if ch in ('"', "`", "["):
                in_quotes = True
                quote_char = "]" if ch == "[" else ch
                quoted = True
                idx += 1
                continue
            if ch == ".":
                part = "".join(buffer).strip()
                if part:
                    parts.append((part, quoted))
                buffer.clear()
                quoted = False
                idx += 1
                continue
            buffer.append(ch)
            idx += 1
        final_part = "".join(buffer).strip()
        if final_part:
            parts.append((final_part, quoted))
        return parts


def discover_catalog_schema(statements: Iterable[str]) -> CatalogSchema:
    """Infer catalog and schema from the provided DDL statements."""

    for statement in statements:
        if not statement:
            continue
        identifier = _DDLTokens.extract_identifier(statement)
        if not identifier:
            continue
        parts = _DDLTokens.split_identifier(identifier)
        if len(parts) < 2:
            continue
        catalog, catalog_quoted = parts[0]
        schema, schema_quoted = parts[1]
        if not catalog or not schema:
            continue
        normalized_catalog = catalog if catalog_quoted else catalog.lower()
        normalized_schema = schema if schema_quoted else schema.lower()
        return CatalogSchema(catalog=normalized_catalog, schema=normalized_schema)
    raise CatalogSchemaDetectionError("Failed to infer catalog and schema from DDL statements")


__all__ = ["CatalogSchemaDetectionError", "CatalogSchema", "discover_catalog_schema"]
