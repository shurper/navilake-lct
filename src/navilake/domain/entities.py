from dataclasses import dataclass
from uuid import UUID

from .value_objects import TaskPayload


@dataclass(frozen=True, slots=True)
class OptimizationTask:
    id: UUID
    payload: TaskPayload
