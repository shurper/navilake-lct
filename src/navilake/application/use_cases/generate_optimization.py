from __future__ import annotations

from ..dto import OptimizationInput, OptimizationOutput
from ..ports.llm import LLMProvider, LLMTraceRecorderFactory


class GenerateOptimizationUseCase:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        tracer_factory: LLMTraceRecorderFactory | None = None,
    ) -> None:
        self._provider = provider
        self._tracer_factory = tracer_factory

    def execute(self, payload: OptimizationInput) -> OptimizationOutput:
        return self._provider.generate(payload, tracer_factory=self._tracer_factory)
