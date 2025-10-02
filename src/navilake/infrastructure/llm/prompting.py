from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from string import Template
from typing import Any, Iterable, Mapping, cast

try:
    import tiktoken
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    tiktoken = cast(Any, None)

from .models import OptimizationInput, QueryWorkloadItem

logger = logging.getLogger(__name__)


DEFAULT_TEMPLATE_RESOURCE = ("navilake.infrastructure.llm.templates", "default_prompt.txt")


@dataclass(slots=True)
class PromptContext:
    catalog: str
    target_schema: str
    new_schema: str
    prompt_version: str
    max_input_tokens: int


class PromptBuilder:
    def __init__(self, template_text: str, context: PromptContext) -> None:
        self._template = Template(template_text)
        self._context = context

    @classmethod
    def from_settings(cls, *, template_path: str | None, context: PromptContext) -> "PromptBuilder":
        template_text = load_template_text(template_path)
        return cls(template_text=template_text, context=context)

    def build(
        self, data: OptimizationInput, *, extra_variables: Mapping[str, Any] | None = None
    ) -> str:
        formatted_queries = self._format_queries(data.queries)
        formatted_ddl = self._format_ddl(data.ddl)
        payload_json = json.dumps(data.model_dump(mode="json"), ensure_ascii=False)
        substitutions: dict[str, Any] = {
            "CATALOG": self._context.catalog,
            "TARGET_SCHEMA_OR_PREFIX": self._context.target_schema,
            "NEW_SCHEMA": self._context.new_schema,
            "PROMPT_VERSION": self._context.prompt_version,
            "DDL_STATEMENTS": formatted_ddl,
            "QUERIES_WITH_FREQUENCY": formatted_queries,
            "FULL_INPUT_JSON": payload_json,
        }
        if extra_variables:
            substitutions.update(extra_variables)
        prompt = self._template.safe_substitute(substitutions)
        self._ensure_within_token_budget(prompt)
        return prompt

    def _format_ddl(self, ddl_statements: Iterable) -> str:
        return "\n\n".join(stmt.normalized() for stmt in ddl_statements)

    def _format_queries(self, queries: list[QueryWorkloadItem]) -> str:
        ordered = sorted(queries, key=lambda item: item.runquantity, reverse=True)
        lines: list[str] = []
        for item in ordered:
            lines.append(f"[{item.runquantity}] {item.queryid}: {item.normalized()}")
        return "\n".join(lines)

    def _ensure_within_token_budget(self, prompt: str) -> None:
        budget = self._context.max_input_tokens
        if budget <= 0:
            return
        estimated_tokens = estimate_tokens(prompt)
        if estimated_tokens > budget:
            msg = (
                "Prompt size exceeds configured token budget: "
                f"estimated={estimated_tokens} budget={budget}"
            )
            raise ValueError(msg)


def load_template_text(template_path: str | None) -> str:
    if template_path:
        path = Path(template_path)
        text = path.read_text(encoding="utf-8")
        return text
    package, resource_name = DEFAULT_TEMPLATE_RESOURCE
    with resources.files(package).joinpath(resource_name).open("r", encoding="utf-8") as fp:
        return fp.read()


def estimate_tokens(text: str) -> int:
    if tiktoken is None:
        return max(len(text) // 4, 1)
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
    except KeyError:  # pragma: no cover
        encoding = tiktoken.get_encoding("r50k_base")
    return len(encoding.encode(text))
