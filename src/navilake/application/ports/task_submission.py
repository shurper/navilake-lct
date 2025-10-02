from __future__ import annotations

from typing import Protocol
from uuid import UUID

from ...domain.entities import OptimizationTask
from ...domain.value_objects import TaskPayload


class TaskSubmissionService(Protocol):
    def submit(self, payload: TaskPayload) -> OptimizationTask: ...

    def discard(self, task_id: UUID) -> None: ...


__all__ = ["TaskSubmissionService"]
