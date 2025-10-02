from __future__ import annotations

from navilake.infrastructure.llm.signals import (
    ResponseSignalParser,
    ResponseSignalRenderer,
    ResponseSignalType,
    find_signal,
)


def test_signal_parser_extracts_marker_and_payload() -> None:
    parser = ResponseSignalParser()
    text = 'Ответ подтвержден [[SIGNAL reuse_previous_payload {"reason": "unchanged"}]]'
    parsed = parser.parse(text)

    assert parsed.text.strip() == "Ответ подтвержден"
    assert len(parsed.signals) == 1
    signal = parsed.signals[0]
    assert signal.matches(ResponseSignalType.REUSE_PREVIOUS_PAYLOAD)
    assert isinstance(signal.payload, dict)
    assert signal.payload["reason"] == "unchanged"


def test_renderer_roundtrip_with_parser() -> None:
    renderer = ResponseSignalRenderer()
    marker = renderer.render(
        ResponseSignalType.NEEDS_HUMAN_REVIEW, {"severity": "high", "notes": "manual"}
    )
    parser = ResponseSignalParser()
    parsed = parser.parse(marker)

    assert parsed.text == ""
    assert len(parsed.signals) == 1
    signal = find_signal(parsed.signals, ResponseSignalType.NEEDS_HUMAN_REVIEW)
    assert signal is not None
    assert signal.payload == {"severity": "high", "notes": "manual"}
