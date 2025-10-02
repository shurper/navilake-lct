from __future__ import annotations

from enum import Enum
from typing import Protocol
from uuid import UUID

from ...domain.value_objects import TaskPayload
from ..dto import OptimizationOutput


class TaskQueueWriter(Protocol):
    """Port for scheduling optimization tasks."""

    def enqueue(self, payload: TaskPayload, *, task_id: UUID | None = None) -> UUID: ...


class TaskStatus(str, Enum):
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"


class TaskStatusReader(Protocol):
    """Port for retrieving task execution status."""

    def get_status(self, task_id: UUID) -> TaskStatus: ...


class TaskResultReader(Protocol):
    """Port for fetching completed task results."""

    def get_result(self, task_id: UUID) -> OptimizationOutput: ...
