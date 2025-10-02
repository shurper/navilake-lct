from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from ...application.ports.llm import LLMTraceRecorder, LLMTraceRecorderFactory

logger = logging.getLogger(__name__)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate(value: str, limit: int) -> str:
    if limit <= 0 or len(value) <= limit:
        return value
    return value[:limit] + f"...<truncated {len(value) - limit} chars>"


class NullLLMTraceRecorder(LLMTraceRecorder):
    """No-op recorder used when tracing is disabled."""

    def store_prompt(self, prompt: str) -> None:  # noqa: D401 - interface implementation
        return None

    def store_response(self, response: str) -> None:
        return None

    def store_result(self, result: Mapping[str, Any]) -> None:
        return None

    def finalize(self, *, status: str, error: str | None = None) -> None:
        return None


class NullLLMTraceRecorderFactory(LLMTraceRecorderFactory):
    def create(self, metadata: Mapping[str, Any] | None = None) -> LLMTraceRecorder:
        return NullLLMTraceRecorder()


@dataclass(slots=True)
class FileLLMTraceRecorder(LLMTraceRecorder):
    enabled: bool
    directory: Path | None
    max_chars: int
    metadata: dict[str, Any] = field(default_factory=dict)
    trace_id: str = field(default_factory=lambda: uuid4().hex)
    prompt: str | None = None
    response: str | None = None
    result: Mapping[str, Any] | None = None
    finalized: bool = False

    def store_prompt(self, prompt: str) -> None:
        self.prompt = prompt

    def store_response(self, response: str) -> None:
        self.response = response

    def store_result(self, result: Mapping[str, Any]) -> None:
        self.result = result

    def finalize(self, *, status: str, error: str | None = None) -> None:
        if self.finalized:
            return
        self.finalized = True
        if not self.enabled:
            return

        entry = {
            "trace_id": self.trace_id,
            "timestamp": _timestamp(),
            "status": status,
            "error": error,
            "metadata": self.metadata,
            "prompt_length": len(self.prompt or ""),
            "response_length": len(self.response or ""),
            "prompt": _truncate(self.prompt or "", self.max_chars),
            "response": _truncate(self.response or "", self.max_chars),
            "result": self.result,
        }

        self._log_entry(entry)
        self._persist(entry)

    def _log_entry(self, entry: Mapping[str, Any]) -> None:
        try:
            payload = json.dumps(entry, ensure_ascii=False)
        except TypeError:  # pragma: no cover - defensive
            payload = str(entry)
        logger.info("llm.trace %s", payload)

    def _persist(self, entry: Mapping[str, Any]) -> None:
        if self.directory is None:
            return
        path = self.directory
        path.mkdir(parents=True, exist_ok=True)
        filename = f"{entry['timestamp'].replace(':', '-')}_{self.trace_id}.json"
        file_path = path / filename
        file_path.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass(slots=True)
class FileLLMTraceRecorderFactory(LLMTraceRecorderFactory):
    enabled: bool
    directory: Path | None
    max_chars: int

    def create(self, metadata: Mapping[str, Any] | None = None) -> LLMTraceRecorder:
        if not self.enabled:
            return NullLLMTraceRecorder()
        return FileLLMTraceRecorder(
            enabled=True,
            directory=self.directory,
            max_chars=self.max_chars,
            metadata=dict(metadata or {}),
        )


def build_factory_from_settings(settings: Any) -> LLMTraceRecorderFactory:
    directory: Path | None = None
    if settings.llm_trace_dir:
        directory = Path(settings.llm_trace_dir)
    return FileLLMTraceRecorderFactory(
        enabled=getattr(settings, "llm_trace_enabled", False),
        directory=directory,
        max_chars=getattr(settings, "llm_trace_max_chars", 0),
    )


__all__ = [
    "FileLLMTraceRecorder",
    "FileLLMTraceRecorderFactory",
    "NullLLMTraceRecorder",
    "NullLLMTraceRecorderFactory",
    "build_factory_from_settings",
]
