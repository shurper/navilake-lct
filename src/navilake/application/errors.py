class TaskNotFoundError(Exception):
    """Raised when a task identifier cannot be resolved by the queue backend."""


class TaskNotReadyError(Exception):
    """Raised when a task result is requested before completion."""


class TaskFailedError(Exception):
    """Raised when a task finishes with a failure state."""
