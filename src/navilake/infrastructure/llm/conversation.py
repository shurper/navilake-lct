from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal, Sequence

MessageRole = Literal["system", "user", "assistant"]


@dataclass(slots=True)
class LLMMessage:
    """Represents a single message in an LLM conversation."""

    role: MessageRole
    content: str


@dataclass(slots=True)
class ConversationState:
    """Mutable conversation history used during multi-step LLM scenarios."""

    _messages: list[LLMMessage] = field(default_factory=list)

    @property
    def messages(self) -> Sequence[LLMMessage]:
        return tuple(self._messages)

    def extend(self, messages: Iterable[LLMMessage]) -> None:
        self._messages.extend(messages)

    def append(self, message: LLMMessage) -> None:
        self._messages.append(message)

    def clear(self) -> None:
        self._messages.clear()


__all__ = ["ConversationState", "LLMMessage", "MessageRole"]
