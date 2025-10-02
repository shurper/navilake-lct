from __future__ import annotations

from functools import lru_cache

from celery import Celery
from fastapi import Depends
from redis import Redis

from ..application.ports.db import SQLQueryExecutor
from ..application.use_cases.get_task_result import GetTaskResultUseCase
from ..application.use_cases.get_task_status import GetTaskStatusUseCase
from ..application.use_cases.schedule_optimization import ScheduleOptimizationJobUseCase
from ..application.use_cases.submit_job import SubmitJobUseCase
from ..core.config import get_settings
from ..domain.repositories import TaskRepository
from ..infrastructure.db.trino_client import TrinoClient
from ..infrastructure.queue.celery_app import celery_app, configure_celery_app
from ..infrastructure.queue.task_queue import CeleryTaskQueue
from ..infrastructure.repositories.redis_task_repo import RedisTaskRepository

_TASK_QUEUE_NAME = "navilake.workers.tasks.optimize_job"


@lru_cache
def get_redis_client() -> Redis[bytes]:
    settings = get_settings()
    client: Redis[bytes] = Redis.from_url(settings.redis_url, decode_responses=False)
    return client


@lru_cache
def get_task_repository() -> TaskRepository:
    settings = get_settings()
    return RedisTaskRepository(
        client=get_redis_client(),
        namespace=settings.redis_task_namespace,
        ttl_seconds=settings.redis_task_ttl_seconds,
        compression_enabled=settings.redis_task_compression_enabled,
    )


@lru_cache
def get_task_queue() -> CeleryTaskQueue:
    settings = get_settings()
    app = _get_configured_celery()
    repository = get_task_repository()

    def _configure(target: Celery) -> None:
        configure_celery_app(target, options=settings.celery_options())

    return CeleryTaskQueue(
        app,
        task_name=_TASK_QUEUE_NAME,
        configure_app=_configure,
        task_repository=repository,
    )


@lru_cache
def get_trino_client() -> SQLQueryExecutor:
    settings = get_settings()
    return TrinoClient.from_settings(settings)


@lru_cache
def _get_configured_celery() -> Celery:
    settings = get_settings()
    configure_celery_app(celery_app, options=settings.celery_options())
    return celery_app


def get_submit_job_use_case(
    repo: TaskRepository = Depends(get_task_repository),
) -> SubmitJobUseCase:
    return SubmitJobUseCase(repo)


def get_schedule_use_case(
    submit_job: SubmitJobUseCase = Depends(get_submit_job_use_case),
    queue: CeleryTaskQueue = Depends(get_task_queue),
) -> ScheduleOptimizationJobUseCase:
    return ScheduleOptimizationJobUseCase(submit_job, queue)


def get_status_use_case(
    queue: CeleryTaskQueue = Depends(get_task_queue),
) -> GetTaskStatusUseCase:
    return GetTaskStatusUseCase(queue)


def get_result_use_case(
    queue: CeleryTaskQueue = Depends(get_task_queue),
) -> GetTaskResultUseCase:
    return GetTaskResultUseCase(queue)


def reset_dependency_cache() -> None:
    if get_redis_client.cache_info().currsize:
        client = get_redis_client()
        close = getattr(client, "close", None)
        if callable(close):  # pragma: no cover - depends on redis version
            close()
    get_task_repository.cache_clear()
    get_task_queue.cache_clear()
    get_trino_client.cache_clear()
    get_redis_client.cache_clear()
    _get_configured_celery.cache_clear()
    get_settings.cache_clear()

    try:
        from ..workers.composition import reset_worker_container

        reset_worker_container()
    except Exception:  # pragma: no cover - defensive fallback if workers unavailable
        pass
