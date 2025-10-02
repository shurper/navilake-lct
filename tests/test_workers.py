from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import pytest

from navilake.application.dto import OptimizationInput, OptimizationOutput
from navilake.application.ports.llm import LLMProvider
from navilake.application.use_cases.generate_optimization import GenerateOptimizationUseCase
from navilake.infrastructure.queue.celery_app import celery_app
from navilake.workers.composition import (
    WorkerContainer,
    get_worker_container,
    reset_worker_container,
    set_worker_container,
    set_worker_container_factory,
)
from navilake.workers.tasks import optimize_job


@dataclass
class _ProbeLLMProvider(LLMProvider):
    result: OptimizationOutput
    last_payload: OptimizationInput | None = None

    def generate(
        self,
        payload: OptimizationInput,
        *,
        tracer_factory: Any | None = None,
    ) -> OptimizationOutput:
        self.last_payload = payload
        return self.result


@pytest.fixture(autouse=True)
def cleanup_worker_container() -> Iterator[None]:
    reset_worker_container()
    yield
    reset_worker_container()


def test_get_worker_container_uses_custom_factory_once() -> None:
    probe = _ProbeLLMProvider(result=OptimizationOutput(ddl=[], migrations=[], queries=[]))
    use_case = GenerateOptimizationUseCase(probe)
    calls = 0

    def factory() -> WorkerContainer:
        nonlocal calls
        calls += 1
        return WorkerContainer(celery_app=celery_app, generate_optimization=use_case)

    set_worker_container_factory(factory)

    first = get_worker_container()
    second = get_worker_container()

    assert first is second
    assert calls == 1


def test_optimize_job_uses_overridden_container() -> None:
    probe = _ProbeLLMProvider(result=OptimizationOutput(ddl=[], migrations=[], queries=[]))
    use_case = GenerateOptimizationUseCase(probe)
    set_worker_container(WorkerContainer(celery_app=celery_app, generate_optimization=use_case))

    payload: dict[str, Any] = {
        "url": "jdbc://host/database",
        "ddl": [{"statement": "CREATE TABLE lake.analytics.example (id INT)"}],
        "queries": [
            {
                "queryid": str(UUID(int=1)),
                "query": "SELECT * FROM lake.analytics.example",
                "runquantity": 1,
            }
        ],
    }

    result = optimize_job(payload)

    assert result == probe.result.model_dump()
    assert isinstance(probe.last_payload, OptimizationInput)
    assert probe.last_payload.url == "jdbc://host/database"
