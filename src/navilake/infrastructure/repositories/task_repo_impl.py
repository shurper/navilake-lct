from __future__ import annotations

from uuid import UUID

from ...domain.entities import OptimizationTask
from ...domain.repositories import TaskRepository


class InMemoryTaskRepository(TaskRepository):
    def __init__(self) -> None:
        self._storage: dict[UUID, OptimizationTask] = {}

    def save(self, task: OptimizationTask) -> None:
        self._storage[task.id] = task

    def get(self, task_id: UUID) -> OptimizationTask | None:
        return self._storage.get(task_id)

    def delete(self, task_id: UUID) -> None:
        self._storage.pop(task_id, None)
