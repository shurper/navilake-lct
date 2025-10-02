from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from navilake.application.dto import OptimizationInput, OptimizationOutput
from navilake.application.errors import TaskNotFoundError, TaskNotReadyError
from navilake.application.ports.task_queue import TaskStatus
from navilake.application.use_cases.get_task_result import GetTaskResultUseCase
from navilake.application.use_cases.get_task_status import GetTaskStatusUseCase
from navilake.application.use_cases.schedule_optimization import ScheduleOptimizationJobUseCase
from navilake.application.use_cases.submit_job import SubmitJobUseCase
from navilake.domain.entities import OptimizationTask
from navilake.domain.value_objects import DDLStatement as DomainDDL
from navilake.domain.value_objects import QueryWorkloadItem as DomainQuery
from navilake.domain.value_objects import TaskPayload
from navilake.infrastructure.repositories.redis_task_repo import RedisTaskRepository
from navilake.infrastructure.repositories.task_repo_impl import InMemoryTaskRepository


class _FakeRedisClient:
    def __init__(self) -> None:
        self.storage: dict[str, tuple[Any, int | None]] = {}

    def set(
        self, key: str, value: str | bytes, ex: int | None = None
    ) -> None:  # pragma: no cover - simple storage
        self.storage[key] = (value, ex)

    def get(self, key: str) -> str | bytes | None:  # pragma: no cover - simple storage
        entry = self.storage.get(key)
        if entry is None:
            return None
        return cast(str | bytes, entry[0])


def test_submit_job_uc() -> None:
    repo = InMemoryTaskRepository()
    uc = SubmitJobUseCase(repo)
    payload = TaskPayload(
        url="jdbc://example",
        ddl=(DomainDDL("CREATE TABLE lake.analytics.t (id INT)"),),
        queries=(
            DomainQuery(
                query_id=UUID("00000000-0000-0000-0000-000000000001"),
                query="SELECT * FROM lake.analytics.t",
                run_quantity=1,
            ),
        ),
    )
    task = uc.execute(payload)
    assert repo.get(task.id) is not None


class _DummyQueue:
    def __init__(self) -> None:
        self.payload: TaskPayload | None = None
        self.passed_task_id: UUID | None = None
        self._status: TaskStatus = TaskStatus.RUNNING
        self._result: OptimizationOutput | None = None

    def enqueue(self, payload: TaskPayload, *, task_id: UUID | None = None) -> UUID:
        assert task_id is not None
        self.payload = payload
        self.passed_task_id = task_id
        return task_id

    def set_status(self, status: TaskStatus) -> None:
        self._status = status

    def get_status(self, task_id: UUID) -> TaskStatus:
        if task_id != self.passed_task_id:
            raise TaskNotFoundError(str(task_id))
        return self._status

    def set_result(self, result: OptimizationOutput | None) -> None:
        self._result = result

    def get_result(self, task_id: UUID) -> OptimizationOutput:
        if task_id != self.passed_task_id:
            raise TaskNotFoundError(str(task_id))
        if self._result is None:
            raise TaskNotReadyError(str(task_id))
        return self._result


class _FailingQueue(_DummyQueue):
    def enqueue(self, payload: TaskPayload, *, task_id: UUID | None = None) -> UUID:
        super().enqueue(payload, task_id=task_id)
        raise RuntimeError("queue failure")


def test_schedule_optimization_uc_reuses_task_id() -> None:
    repo = InMemoryTaskRepository()
    submit_job = SubmitJobUseCase(repo)
    queue = _DummyQueue()
    use_case = ScheduleOptimizationJobUseCase(submit_job, queue)

    data = OptimizationInput.model_validate(
        {
            "url": "jdbc://example",
            "ddl": [{"statement": "CREATE TABLE lake.analytics.t (id INT)"}],
            "queries": [
                {
                    "queryid": "00000000-0000-0000-0000-000000000001",
                    "query": "SELECT * FROM lake.analytics.t",
                    "runquantity": 1,
                }
            ],
        }
    )

    task_id = use_case.execute(data)

    assert queue.passed_task_id == task_id
    stored_task = repo.get(task_id)
    assert stored_task is not None
    assert stored_task.payload.url == "jdbc://example"


def test_schedule_optimization_uc_rolls_back_on_queue_failure() -> None:
    repo = InMemoryTaskRepository()
    submit_job = SubmitJobUseCase(repo)
    queue = _FailingQueue()
    use_case = ScheduleOptimizationJobUseCase(submit_job, queue)

    data = OptimizationInput.model_validate(
        {
            "url": "jdbc://example",
            "ddl": [{"statement": "CREATE TABLE lake.analytics.t (id INT)"}],
            "queries": [
                {
                    "queryid": "00000000-0000-0000-0000-000000000001",
                    "query": "SELECT * FROM lake.analytics.t",
                    "runquantity": 1,
                }
            ],
        }
    )

    with pytest.raises(RuntimeError):
        use_case.execute(data)

    assert queue.passed_task_id is not None
    assert repo.get(queue.passed_task_id) is None


def test_get_task_status_uc_returns_queue_status() -> None:
    queue = _DummyQueue()
    task_id = uuid4()
    queue.passed_task_id = task_id
    queue.set_status(TaskStatus.DONE)
    use_case = GetTaskStatusUseCase(queue)

    status = use_case.execute(task_id)

    assert status == TaskStatus.DONE


def test_get_task_result_uc_returns_output() -> None:
    queue = _DummyQueue()
    task_id = uuid4()
    queue.passed_task_id = task_id
    expected = OptimizationOutput(ddl=[], migrations=[], queries=[])
    queue.set_result(expected)
    use_case = GetTaskResultUseCase(queue)

    result = use_case.execute(task_id)

    assert result == expected


def test_get_task_result_uc_raises_when_not_ready() -> None:
    queue = _DummyQueue()
    task_id = uuid4()
    queue.passed_task_id = task_id
    use_case = GetTaskResultUseCase(queue)

    with pytest.raises(TaskNotReadyError):
        use_case.execute(task_id)


def test_redis_task_repository_roundtrip() -> None:
    fake = _FakeRedisClient()
    repo = RedisTaskRepository(cast(Any, fake), namespace="test")
    payload = TaskPayload(
        url="jdbc://example",
        ddl=(DomainDDL("CREATE TABLE lake.analytics.t (id INT)"),),
        queries=(
            DomainQuery(
                query_id=UUID("00000000-0000-0000-0000-000000000001"),
                query="SELECT * FROM lake.analytics.t",
                run_quantity=1,
            ),
        ),
    )
    task = OptimizationTask(id=uuid4(), payload=payload)

    repo.save(task)
    restored = repo.get(task.id)

    assert restored == task
