from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable


class ResponseSignalType(str, Enum):
    """Predefined signal identifiers returned by the LLM."""

    REUSE_PREVIOUS_PAYLOAD = "reuse_previous_payload"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


@dataclass(frozen=True, slots=True)
class ResponseSignal:
    """Represents a structured directive emitted by the LLM response."""

    name: str
    payload: Any | None = None

    def matches(self, signal_type: ResponseSignalType | str) -> bool:
        target = signal_type.value if isinstance(signal_type, ResponseSignalType) else signal_type
        return self.name == target


@dataclass(frozen=True, slots=True)
class ParsedResponse:
    """Projection of the assistant message after extracting signals."""

    text: str
    signals: tuple[ResponseSignal, ...]


class ResponseSignalParser:
    """Parses specially formatted signal blocks from a model response."""

    _prefix = "[[SIGNAL"
    _suffix = "]]"

    def parse(self, raw_text: str) -> ParsedResponse:
        if not raw_text:
            return ParsedResponse(text="", signals=())

        index = 0
        length = len(raw_text)
        cleaned_parts: list[str] = []
        signals: list[ResponseSignal] = []

        while index < length:
            start = raw_text.find(self._prefix, index)
            if start == -1:
                cleaned_parts.append(raw_text[index:])
                break

            cleaned_parts.append(raw_text[index:start])
            end = raw_text.find(self._suffix, start + len(self._prefix))
            if end == -1:
                cleaned_parts.append(raw_text[start:])
                break

            block = raw_text[start + 2 : end].strip()
            signal = self._decode_block(block)
            if signal is not None:
                signals.append(signal)
            else:
                cleaned_parts.append(raw_text[start : end + len(self._suffix)])

            index = end + len(self._suffix)

        cleaned_text = "".join(cleaned_parts)
        return ParsedResponse(text=cleaned_text, signals=tuple(signals))

    def _decode_block(self, block: str) -> ResponseSignal | None:
        if not block:
            return None
        parts = block.split(maxsplit=2)
        if len(parts) < 2:
            return None
        header, name = parts[0], parts[1]
        if header != "SIGNAL":
            return None
        payload: Any | None = None
        if len(parts) == 3:
            payload_text = parts[2].strip()
            if payload_text:
                payload = self._parse_payload(payload_text)
        return ResponseSignal(name=name, payload=payload)

    def _parse_payload(self, payload_text: str) -> Any:
        try:
            return json.loads(payload_text)
        except json.JSONDecodeError:
            return payload_text


class ResponseSignalRenderer:
    """Renders signal blocks to embed into LLM prompt templates."""

    def render(
        self,
        signal: ResponseSignalType | str,
        payload: Any | None = None,
        *,
        ensure_ascii: bool = False,
    ) -> str:
        name = signal.value if isinstance(signal, ResponseSignalType) else signal
        if payload is None:
            payload_repr = ""
        else:
            payload_repr = " " + json.dumps(payload, ensure_ascii=ensure_ascii, default=str)
        return f"[[SIGNAL {name}{payload_repr}]]"


def find_signal(
    signals: Iterable[ResponseSignal], signal_type: ResponseSignalType | str
) -> ResponseSignal | None:
    target = signal_type.value if isinstance(signal_type, ResponseSignalType) else signal_type
    for signal in signals:
        if signal.name == target:
            return signal
    return None


__all__ = [
    "ParsedResponse",
    "ResponseSignal",
    "ResponseSignalParser",
    "ResponseSignalRenderer",
    "ResponseSignalType",
    "find_signal",
]
