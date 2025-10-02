from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(slots=True)
class RetryPolicy:
    """Configuration for retrying transient LLM call failures."""

    max_attempts: int = 3
    initial_delay_seconds: float = 1.0
    multiplier: float = 2.0
    max_delay_seconds: float = 30.0
    retryable: Sequence[type[BaseException]] = ()

    def should_retry(self, attempt: int, exc: BaseException) -> bool:
        if attempt >= self.max_attempts:
            return False
        if not self.retryable:
            return False
        return any(isinstance(exc, candidate) for candidate in self.retryable)

    def next_delay(self, attempt: int) -> float:
        if attempt <= 0:
            return 0.0
        exponent = attempt - 1
        delay = self.initial_delay_seconds * math.pow(self.multiplier, exponent)
        return min(delay, self.max_delay_seconds)


Sleeper = Callable[[float], None]


def no_sleep(_: float) -> None:
    """Sleeper helper for tests that should not actually wait."""


__all__ = [
    "RetryPolicy",
    "Sleeper",
    "no_sleep",
]
