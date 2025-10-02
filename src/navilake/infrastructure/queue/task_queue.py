from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Mapping, Protocol, cast, runtime_checkable
from uuid import UUID

from celery import Celery
from celery.result import AsyncResult

from ...application.dto import OptimizationOutput
from ...application.errors import TaskFailedError, TaskNotFoundError, TaskNotReadyError
from ...application.ports.task_queue import (
    TaskQueueWriter,
    TaskResultReader,
    TaskStatus,
    TaskStatusReader,
)
from ...domain.repositories import TaskRepository
from ...domain.value_objects import TaskPayload
from ..llm.responses import LLMResponseParser


@runtime_checkable
class _AsyncResultProto(Protocol):
    id: str
    status: str

    def ready(self) -> bool: ...

    def failed(self) -> bool: ...

    @property
    def result(self) -> Any: ...


@runtime_checkable
class _RegisteredTaskProto(Protocol):
    def apply_async(self, args: Iterable[Any], **kwargs: Any) -> _AsyncResultProto: ...


@runtime_checkable
class _CeleryConfigProto(Protocol):
    task_always_eager: bool


class CeleryTaskQueue(TaskQueueWriter, TaskStatusReader, TaskResultReader):
    def __init__(
        self,
        app: Celery,
        *,
        task_name: str,
        configure_app: Callable[[Celery], None] | None = None,
        response_parser: LLMResponseParser | None = None,
        task_repository: TaskRepository | None = None,
    ) -> None:
        self._app = app
        self._task_name = task_name
        self._configure_app = configure_app
        self._response_parser = response_parser or LLMResponseParser()
        self._eager_results: Dict[str, _AsyncResultProto] = {}
        self._task_repository = task_repository

    def enqueue(self, payload: TaskPayload, *, task_id: UUID | None = None) -> UUID:
        self._ensure_configured()
        tasks_mapping = cast(Mapping[str, _RegisteredTaskProto], self._app.tasks)
        task = tasks_mapping.get(self._task_name)
        if task is None:  # pragma: no cover - defensive
            raise RuntimeError(f"Task '{self._task_name}' is not registered")

        options: dict[str, Any] = {}
        if task_id is not None:
            options["task_id"] = str(task_id)

        async_result: _AsyncResultProto = task.apply_async(args=[payload.to_dict()], **options)
        config = cast(_CeleryConfigProto, self._app.conf)
        if config.task_always_eager and async_result.ready():
            self._eager_results[str(async_result.id)] = async_result
        try:
            return UUID(async_result.id)
        except ValueError as exc:  # pragma: no cover - defensive
            raise RuntimeError("Celery returned a non-UUID task id") from exc

    def get_status(self, task_id: UUID) -> TaskStatus:
        self._ensure_configured()
        self._ensure_known_task(task_id)
        async_result = self._async_result(task_id)
        if async_result.ready():
            if async_result.failed():
                return TaskStatus.FAILED
            return TaskStatus.DONE
        return self._map_status(async_result.status)

    def get_result(self, task_id: UUID) -> OptimizationOutput:
        self._ensure_configured()
        self._ensure_known_task(task_id)
        async_result = self._async_result(task_id)
        if not async_result.ready():
            raise TaskNotReadyError(str(task_id))
        if async_result.failed():
            raise TaskFailedError(str(task_id))

        data = async_result.result
        return self._response_parser.parse(data)

    def _async_result(self, task_id: UUID) -> _AsyncResultProto:
        key = str(task_id)
        stored = self._eager_results.get(key)
        if stored is not None:
            return stored
        result = cast(_AsyncResultProto, AsyncResult(key, app=self._app))
        return result

    def _map_status(self, status: str) -> TaskStatus:
        normalized = status.upper()
        if normalized == "SUCCESS":
            return TaskStatus.DONE
        if normalized in {"FAILURE", "REVOKED"}:
            return TaskStatus.FAILED
        if normalized in {"PENDING", "RETRY", "STARTED"}:
            return TaskStatus.RUNNING
        return TaskStatus.UNKNOWN

    def _ensure_configured(self) -> None:
        if self._configure_app is None:
            return
        self._configure_app(self._app)

    def _ensure_known_task(self, task_id: UUID) -> None:
        if self._task_repository is None:
            return
        task = self._task_repository.get(task_id)
        if task is None:
            raise TaskNotFoundError(str(task_id))
