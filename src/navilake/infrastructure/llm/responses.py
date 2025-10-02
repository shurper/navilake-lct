from __future__ import annotations

import json
import re
from typing import Any, Mapping

from ...application.dto import OptimizationInput, OptimizationOutput


class LLMResponseParser:
    _CODE_FENCE_PATTERN = re.compile(
        r"```(?P<lang>[\w+-]*)\s*\n(?P<content>[\s\S]*?)```", re.MULTILINE
    )

    def parse(self, raw_response: str | Mapping[str, Any] | Any) -> OptimizationOutput:
        if isinstance(raw_response, OptimizationOutput):
            return raw_response
        if isinstance(raw_response, str):
            cleaned = self._strip_markdown_fences(raw_response)
            return OptimizationOutput.model_validate_json(cleaned)
        if isinstance(raw_response, Mapping):
            return OptimizationOutput.model_validate(dict(raw_response))
        if hasattr(raw_response, "model_dump") and callable(getattr(raw_response, "model_dump")):
            dumped = raw_response.model_dump()
            return OptimizationOutput.model_validate(dumped)
        if raw_response is None:
            return OptimizationOutput.model_validate({})
        serialized = json.dumps(raw_response, default=str)
        return OptimizationOutput.model_validate_json(serialized)

    def serialize(self, raw_response: str | Mapping[str, Any] | Any) -> str:
        if isinstance(raw_response, str):
            return raw_response
        return json.dumps(raw_response, ensure_ascii=False, default=str)

    def _strip_markdown_fences(self, raw_text: str) -> str:
        stripped = raw_text.strip()
        candidate = self._extract_json_block(stripped)
        if candidate is not None:
            return candidate
        return stripped

    def _extract_json_block(self, text: str) -> str | None:
        for match in self._CODE_FENCE_PATTERN.finditer(text):
            language = (match.group("lang") or "").lower()
            if language and not language.startswith("json"):
                continue
            content = match.group("content").strip()
            if not content:
                continue
            if self._looks_like_json(content):
                return content
        return None

    @staticmethod
    def _looks_like_json(content: str) -> bool:
        first = content.lstrip()
        return bool(first) and first[0] in "[{"


class OptimizationOutputValidator:
    def __init__(self, *, require_schema_first: bool = True) -> None:
        self._require_schema_first = require_schema_first

    def validate(self, payload: OptimizationInput, output: OptimizationOutput) -> None:
        if self._require_schema_first:
            output.ensure_create_schema_first()
        original_ids = {str(item.queryid) for item in payload.queries}
        output.ensure_query_ids_preserved(original_ids)


__all__ = ["LLMResponseParser", "OptimizationOutputValidator"]
