from __future__ import annotations

from typing import Any, Callable, TypeVar, cast

from ..application.dto import OptimizationInput
from ..infrastructure.queue.celery_app import celery_app
from .composition import configure_worker_celery_app, get_worker_container

_TaskCallable = TypeVar("_TaskCallable", bound=Callable[..., Any])


# Apply broker/backend settings at import so ``celery -A navilake.workers.tasks`` picks them up.
configure_worker_celery_app()


def _typed_task(**options: Any) -> Callable[[_TaskCallable], _TaskCallable]:
    decorator = cast("Callable[[_TaskCallable], _TaskCallable]", celery_app.task(**options))
    return decorator


@_typed_task(name="navilake.workers.tasks.optimize_job")
def optimize_job(payload: dict[str, Any]) -> dict[str, Any]:
    data: OptimizationInput = OptimizationInput.model_validate(payload)
    container = get_worker_container()
    result = container.generate_optimization.execute(data)
    serialized_result: dict[str, Any] = result.model_dump()
    return serialized_result
