from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict
from uuid import UUID, uuid4

import pytest

from navilake.application.dto import OptimizationOutput, OutputQuery, OutputStatement
from navilake.application.errors import TaskNotFoundError
from navilake.application.ports.task_queue import TaskStatus
from navilake.domain.entities import OptimizationTask
from navilake.domain.repositories import TaskRepository
from navilake.domain.value_objects import DDLStatement, QueryWorkloadItem, TaskPayload
from navilake.infrastructure.queue.task_queue import CeleryTaskQueue, LLMResponseParser


class _FakeCeleryApp:
    def __init__(self) -> None:
        self.tasks: Dict[str, Any] = {}
        self.conf = SimpleNamespace(task_always_eager=False)


class _EmptyRepository(TaskRepository):
    def save(self, task: OptimizationTask) -> None:
        del task  # pragma: no cover - unused in test scenario

    def get(self, task_id: UUID) -> OptimizationTask | None:
        del task_id
        return None

    def delete(self, task_id: UUID) -> None:
        del task_id  # pragma: no cover - unused in test scenario


class _InMemoryRepository(TaskRepository):
    def __init__(self) -> None:
        self._storage: Dict[UUID, OptimizationTask] = {}

    def save(self, task: OptimizationTask) -> None:
        self._storage[task.id] = task

    def get(self, task_id: UUID) -> OptimizationTask | None:
        return self._storage.get(task_id)

    def delete(self, task_id: UUID) -> None:
        self._storage.pop(task_id, None)


class _ReadyAsyncResult:
    def __init__(self, task_id: UUID, result: OptimizationOutput) -> None:
        self.id = str(task_id)
        self.status = "SUCCESS"
        self._result = result

    def ready(self) -> bool:
        return True

    def failed(self) -> bool:
        return False

    @property
    def result(self) -> OptimizationOutput:
        return self._result


def _make_payload() -> TaskPayload:
    return TaskPayload(
        url="jdbc://example",
        ddl=(DDLStatement("CREATE TABLE lake.analytics.t (id INT)"),),
        queries=(
            QueryWorkloadItem(
                query_id=uuid4(),
                query="SELECT * FROM lake.analytics.t",
                run_quantity=1,
            ),
        ),
    )


def test_get_status_raises_task_not_found_when_repository_lacks_task() -> None:
    queue = CeleryTaskQueue(
        _FakeCeleryApp(),
        task_name="navilake.workers.tasks.optimize_job",
        response_parser=LLMResponseParser(),
        task_repository=_EmptyRepository(),
    )

    with pytest.raises(TaskNotFoundError):
        queue.get_status(uuid4())


def test_get_result_returns_parsed_output_when_task_known(monkeypatch: pytest.MonkeyPatch) -> None:
    task_id = uuid4()
    payload = _make_payload()
    repo = _InMemoryRepository()
    repo.save(OptimizationTask(id=task_id, payload=payload))

    output = OptimizationOutput(
        ddl=[OutputStatement(statement="CREATE SCHEMA IF NOT EXISTS lake.optimized")],
        migrations=[],
        queries=[
            OutputQuery(
                queryid=payload.queries[0].query_id.hex,
                query="SELECT * FROM lake.optimized.table",
            )
        ],
    )

    ready_result = _ReadyAsyncResult(task_id, output)
    results = {str(task_id): ready_result}

    def _fake_async_result(requested_id: str, app: Any | None = None) -> _ReadyAsyncResult:
        del app
        try:
            return results[str(requested_id)]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AssertionError(f"Unexpected task id: {requested_id}") from exc

    monkeypatch.setattr("navilake.infrastructure.queue.task_queue.AsyncResult", _fake_async_result)

    queue = CeleryTaskQueue(
        _FakeCeleryApp(),
        task_name="navilake.workers.tasks.optimize_job",
        response_parser=LLMResponseParser(),
        task_repository=repo,
    )

    result = queue.get_result(task_id)
    assert isinstance(result, OptimizationOutput)
    assert result.ddl[0].statement.startswith("CREATE SCHEMA")

    status = queue.get_status(task_id)
    assert status == TaskStatus.DONE
