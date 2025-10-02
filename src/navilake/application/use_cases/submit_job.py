from __future__ import annotations

from uuid import UUID, uuid4

from ...domain.entities import OptimizationTask
from ...domain.repositories import TaskRepository
from ...domain.value_objects import TaskPayload
from ..ports.task_submission import TaskSubmissionService


class SubmitJobUseCase(TaskSubmissionService):
    def __init__(self, repo: TaskRepository) -> None:
        self._repo = repo

    def submit(self, payload: TaskPayload) -> OptimizationTask:
        task = OptimizationTask(id=uuid4(), payload=payload)
        self._repo.save(task)
        return task

    # Retained for backward compatibility with legacy callers
    def execute(self, payload: TaskPayload) -> OptimizationTask:
        return self.submit(payload)

    def discard(self, task_id: UUID) -> None:
        self._repo.delete(task_id)
