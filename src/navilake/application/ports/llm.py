from __future__ import annotations

from typing import Any, Mapping, Protocol

from ..dto import OptimizationInput, OptimizationOutput


class LLMTraceRecorder(Protocol):
    """Captures prompt/response lifecycle for optimization requests."""

    def store_prompt(self, prompt: str) -> None: ...

    def store_response(self, response: str) -> None: ...

    def store_result(self, result: Mapping[str, Any]) -> None: ...

    def finalize(self, *, status: str, error: str | None = None) -> None: ...


class LLMTraceRecorderFactory(Protocol):
    """Creates trace recorders for LLM interactions."""

    def create(self, metadata: Mapping[str, Any] | None = None) -> LLMTraceRecorder: ...


class LLMProvider(Protocol):
    """Produces optimization suggestions via an underlying LLM provider."""

    def generate(
        self,
        payload: OptimizationInput,
        *,
        tracer_factory: LLMTraceRecorderFactory | None = None,
    ) -> OptimizationOutput: ...
