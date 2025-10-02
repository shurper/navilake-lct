from __future__ import annotations

from uuid import UUID

from ..dto import OptimizationOutput
from ..ports.task_queue import TaskResultReader


class GetTaskResultUseCase:
    def __init__(self, result_reader: TaskResultReader) -> None:
        self._result_reader = result_reader

    def execute(self, task_id: UUID) -> OptimizationOutput:
        return self._result_reader.get_result(task_id)
