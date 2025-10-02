from __future__ import annotations

from abc import ABC, abstractmethod
from uuid import UUID

from .entities import OptimizationTask


class TaskRepository(ABC):
    @abstractmethod
    def save(self, task: OptimizationTask) -> None: ...

    @abstractmethod
    def get(self, task_id: UUID) -> OptimizationTask | None: ...

    @abstractmethod
    def delete(self, task_id: UUID) -> None: ...
