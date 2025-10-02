from __future__ import annotations

from contextlib import suppress
from uuid import UUID

from ...domain.value_objects import DDLStatement, QueryWorkloadItem, TaskPayload
from ..dto import OptimizationInput
from ..ports.task_queue import TaskQueueWriter
from ..ports.task_submission import TaskSubmissionService


class ScheduleOptimizationJobUseCase:
    def __init__(self, submission: TaskSubmissionService, queue: TaskQueueWriter) -> None:
        self._submission = submission
        self._queue = queue

    def execute(self, payload: OptimizationInput) -> UUID:
        task_payload = self._build_payload(payload)
        task = self._submission.submit(task_payload)
        try:
            task_id = self._queue.enqueue(task_payload, task_id=task.id)
        except Exception:
            with suppress(Exception):
                self._submission.discard(task.id)
            raise
        if task_id != task.id:
            with suppress(Exception):
                self._submission.discard(task.id)
            msg = "Queue returned unexpected task identifier"
            raise RuntimeError(msg)
        return task_id

    def _build_payload(self, payload: OptimizationInput) -> TaskPayload:
        ddl = tuple(DDLStatement(statement=item.normalized()) for item in payload.ddl)
        queries = tuple(
            QueryWorkloadItem(
                query_id=item.queryid,
                query=item.normalized(),
                run_quantity=item.runquantity,
            )
            for item in payload.queries
        )
        return TaskPayload(url=payload.url, ddl=ddl, queries=queries)
