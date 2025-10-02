from navilake.domain.services import (
    CatalogSchemaDetectionError,
    discover_catalog_schema,
)


def test_discover_catalog_schema_from_create_table() -> None:
    ddl = [
        "CREATE TABLE quests.public.h_author ( id integer ) WITH ( format = 'PARQUET' )",
    ]
    result = discover_catalog_schema(ddl)
    assert result.catalog == "quests"
    assert result.schema == "public"


def test_discover_catalog_schema_handles_quoted_identifiers() -> None:
    ddl = [
        'CREATE TABLE "Quests"."Public"."h_author" ( id integer )',
    ]
    result = discover_catalog_schema(ddl)
    assert result.catalog == "Quests"
    assert result.schema == "Public"


def test_discover_catalog_schema_falls_back_to_schema_statement() -> None:
    ddl = [
        "CREATE SCHEMA IF NOT EXISTS sandbox.optimized",
        "CREATE TABLE optimized.table_a ( id integer )",
    ]
    result = discover_catalog_schema(ddl)
    assert result.catalog == "sandbox"
    assert result.schema == "optimized"


def test_discover_catalog_schema_raises_when_not_found() -> None:
    ddl = [
        "DROP TABLE old.table_a",
    ]
    try:
        discover_catalog_schema(ddl)
    except CatalogSchemaDetectionError as exc:
        assert "Failed to infer" in str(exc)
    else:  # pragma: no cover - defensive
        assert False, "expected failure"
