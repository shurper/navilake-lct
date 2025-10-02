from __future__ import annotations

import json

from navilake.infrastructure.llm.responses import LLMResponseParser


def _sample_output() -> dict[str, object]:
    return {
        "ddl": [
            {"statement": "CREATE SCHEMA IF NOT EXISTS lakehouse.optimized"},
            {"statement": "CREATE TABLE lakehouse.optimized.example (id INT)"},
        ],
        "migrations": [],
        "queries": [],
    }


def test_parser_accepts_markdown_fenced_json() -> None:
    parser = LLMResponseParser()
    payload = json.dumps(_sample_output(), indent=2)
    markdown = f"```json\n{payload}\n```"

    result = parser.parse(markdown)

    assert result.ddl[0].statement == "CREATE SCHEMA IF NOT EXISTS lakehouse.optimized"


def test_parser_handles_surrounding_text_with_code_fence() -> None:
    parser = LLMResponseParser()
    payload = json.dumps(_sample_output(), indent=2)
    markdown = f"Ответ модели:\n```json\n{payload}\n```\nСпасибо!"

    result = parser.parse(markdown)

    assert [item.statement for item in result.ddl] == [
        "CREATE SCHEMA IF NOT EXISTS lakehouse.optimized",
        "CREATE TABLE lakehouse.optimized.example (id INT)",
    ]
