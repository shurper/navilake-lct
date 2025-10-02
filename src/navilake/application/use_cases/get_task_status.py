from __future__ import annotations

from uuid import UUID

from ..ports.task_queue import TaskStatus, TaskStatusReader


class GetTaskStatusUseCase:
    def __init__(self, status_reader: TaskStatusReader) -> None:
        self._status_reader = status_reader

    def execute(self, task_id: UUID) -> TaskStatus:
        return self._status_reader.get_status(task_id)
