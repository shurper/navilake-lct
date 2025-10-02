import os
from collections.abc import Iterator
from typing import Any
from uuid import UUID, uuid4

os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("REDIS_TASK_TTL_SECONDS", "0")
import pytest
from fastapi.testclient import TestClient

from navilake.api.dependencies import (
    get_status_use_case,
    get_task_queue,
    get_task_repository,
    reset_dependency_cache,
)
from navilake.api.main import app
from navilake.application.dto import OptimizationOutput, OutputQuery, OutputStatement
from navilake.application.errors import TaskNotFoundError
from navilake.application.ports.task_queue import TaskStatus
from navilake.application.use_cases.get_task_status import GetTaskStatusUseCase
from navilake.infrastructure.repositories.task_repo_impl import InMemoryTaskRepository


class _TestTaskQueue:
    def __init__(self, *, repository: InMemoryTaskRepository) -> None:
        self._repository = repository
        self._statuses: dict[str, TaskStatus] = {}
        self._results: dict[str, OptimizationOutput] = {}
        self._payloads: dict[str, Any] = {}

    def __copy__(self) -> "_TestTaskQueue":  # pragma: no cover - infrastructure detail
        return self

    def __deepcopy__(
        self, memo: dict[int, object]
    ) -> "_TestTaskQueue":  # pragma: no cover - infrastructure detail
        return self

    def enqueue(self, payload: Any, *, task_id: UUID | None = None) -> UUID:
        assert task_id is not None
        # Ensure task присутствует в репозитории, иначе имитируем инфраструктурную ошибку
        stored = self._repository.get(task_id)
        ddl_statement = "CREATE SCHEMA IF NOT EXISTS lake.optimized"
        queries_source = (
            stored.payload.queries if stored is not None else getattr(payload, "queries", ())
        )
        result = OptimizationOutput(
            ddl=[OutputStatement(statement=ddl_statement)],
            migrations=[],
            queries=[
                OutputQuery(queryid=str(item.query_id), query=item.query) for item in queries_source
            ],
        )
        key = str(task_id)
        self._payloads[key] = payload
        self._statuses[key] = TaskStatus.DONE
        self._results[key] = result
        return task_id

    def get_status(self, task_id: UUID) -> TaskStatus:
        key = str(task_id)
        if key not in self._statuses:
            stored = self._repository.get(task_id)
            payload = stored.payload if stored is not None else self._payloads.get(key)
            if payload is None:
                raise TaskNotFoundError(key)
            # Regenerate deterministic success артефакты.
            self.enqueue(payload, task_id=task_id)
        return self._statuses[key]

    def get_result(self, task_id: UUID) -> OptimizationOutput:
        key = str(task_id)
        try:
            return self._results[key]
        except KeyError as exc:
            stored = self._repository.get(task_id)
            payload = stored.payload if stored is not None else self._payloads.get(key)
            if payload is None:
                raise TaskNotFoundError(key) from exc
            self.enqueue(payload, task_id=task_id)
            return self._results[key]


@pytest.fixture()
def client() -> Iterator[TestClient]:
    reset_dependency_cache()
    repo = InMemoryTaskRepository()
    queue = _TestTaskQueue(repository=repo)
    app.dependency_overrides[get_task_repository] = lambda repo=repo: repo
    app.dependency_overrides[get_task_queue] = lambda queue=queue: queue
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.pop(get_task_repository, None)
    app.dependency_overrides.pop(get_task_queue, None)
    reset_dependency_cache()


def _valid_payload() -> dict:
    return {
        "url": "jdbc://host/database?login=user&password=pass",
        "ddl": [
            {"statement": "CREATE TABLE lake.analytics.example (id INT)"},
        ],
        "queries": [
            {
                "queryid": "00000000-0000-0000-0000-000000000001",
                "query": "SELECT id FROM lake.analytics.example",
                "runquantity": 1,
            }
        ],
    }


def test_new_status_cycle(client: TestClient) -> None:
    resp = client.post("/new", json=_valid_payload())
    assert resp.status_code == 200
    taskid = resp.json()["taskid"]
    assert taskid

    resp = client.get(f"/status?task_id={taskid}")
    assert resp.status_code == 200

    resp = client.get(f"/getresult?task_id={taskid}")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["ddl"], "Expected ddl statements in response"


def test_new_task_invalid_url(client: TestClient) -> None:
    payload = _valid_payload()
    payload["url"] = "http://example.com"
    resp = client.post("/new", json=payload)
    assert resp.status_code == 422


def test_new_task_duplicate_queryid(client: TestClient) -> None:
    payload = _valid_payload()
    duplicate = payload["queries"][0].copy()
    duplicate["query"] = "SELECT id FROM lake.analytics.example WHERE id = 1"
    payload["queries"].append(duplicate)
    resp = client.post("/new", json=payload)
    assert resp.status_code == 422


def test_new_task_missing_catalog_schema(client: TestClient) -> None:
    payload = _valid_payload()
    payload["ddl"][0]["statement"] = "CREATE TABLE example (id INT)"
    resp = client.post("/new", json=payload)
    assert resp.status_code == 422


class _FixedStatusUseCase(GetTaskStatusUseCase):
    def __init__(self) -> None:
        super().__init__(status_reader=None)  # type: ignore[arg-type]

    def execute(self, task_id: UUID) -> TaskStatus:
        return TaskStatus.FAILED


def test_status_endpoint_returns_enum_value(client: TestClient) -> None:
    app.dependency_overrides[get_status_use_case] = lambda: _FixedStatusUseCase()
    try:
        resp = client.get(f"/status?task_id={uuid4()}")
        assert resp.status_code == 200
        assert resp.json() == {"status": "FAILED"}
    finally:
        app.dependency_overrides.pop(get_status_use_case, None)
