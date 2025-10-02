from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import pytest

from navilake.application.dto import OptimizationInput, OptimizationOutput
from navilake.infrastructure.llm.conversation import ConversationState, LLMMessage
from navilake.infrastructure.llm.dispatchers import (
    LLMDispatchError,
    LLMDispatchOptions,
    LLMDispatchResult,
    StubLLMDispatcher,
)
from navilake.infrastructure.llm.resilience import RetryPolicy, no_sleep
from navilake.infrastructure.llm.responses import LLMResponseParser
from navilake.infrastructure.llm.scenarios import (
    ScenarioContext,
    ScenarioRunner,
    ScenarioSnapshot,
    ScenarioStateRepository,
    ScenarioStep,
)
from navilake.infrastructure.llm.signals import ResponseSignal


def _stub_input() -> OptimizationInput:
    return OptimizationInput.model_validate(
        {
            "url": "jdbc://example",
            "ddl": [{"statement": "CREATE TABLE quests.public.test (id INT)"}],
            "queries": [
                {
                    "queryid": "00000000-0000-0000-0000-000000000001",
                    "query": "SELECT 1",
                    "runquantity": 1,
                }
            ],
        }
    )


class TransientDispatcher(StubLLMDispatcher):
    def __init__(self) -> None:
        super().__init__(new_schema="optimized")
        self.calls = 0

    def dispatch(
        self,
        messages: Sequence[LLMMessage],
        payload: OptimizationInput,
        *,
        options: LLMDispatchOptions | None = None,
    ) -> LLMDispatchResult:
        self.calls += 1
        if self.calls == 1:
            raise LLMDispatchError("transient failure")
        return super().dispatch(messages, payload, options=options)


class FailingDispatcher(StubLLMDispatcher):
    def __init__(self) -> None:
        super().__init__(new_schema="optimized")
        self.calls = 0

    def dispatch(
        self,
        messages: Sequence[LLMMessage],
        payload: OptimizationInput,
        *,
        options: LLMDispatchOptions | None = None,
    ) -> LLMDispatchResult:
        self.calls += 1
        raise LLMDispatchError("permanent failure")


@dataclass(slots=True)
class RecordingStateRepository(ScenarioStateRepository):
    saved: list[ScenarioSnapshot]
    cleared: list[str]

    def save(self, snapshot: ScenarioSnapshot) -> None:
        self.saved.append(snapshot)

    def load(self, scenario_id: str) -> ScenarioSnapshot | None:
        for item in reversed(self.saved):
            if item.scenario_id == scenario_id:
                return item
        return None

    def clear(self, scenario_id: str) -> None:
        self.cleared.append(scenario_id)


def test_scenario_runner_retries_transient_failures() -> None:
    payload = _stub_input()
    conversation = ConversationState()
    parser = LLMResponseParser()
    context = ScenarioContext(payload=payload, conversation=conversation)

    def _prompt(_: ScenarioContext) -> str:
        return "prompt"

    def _handle(ctx: ScenarioContext, raw: Any) -> None:
        ctx.store("result", parser.parse(raw))

    dispatcher = TransientDispatcher()
    runner = ScenarioRunner(
        dispatcher,
        response_serializer=parser.serialize,
        retry_policy=RetryPolicy(max_attempts=3, retryable=(LLMDispatchError,)),
        sleeper=no_sleep,
    )

    class SingleScenario:
        def steps(self, _: ScenarioContext) -> Sequence[ScenarioStep]:
            return [ScenarioStep(name="single", prompt_factory=_prompt, response_handler=_handle)]

    result = runner.run(context, scenario=SingleScenario())

    stored = result.retrieve("result")
    assert isinstance(stored, OptimizationOutput)
    assert dispatcher.calls == 2


def test_scenario_runner_propagates_after_retry_exhausted() -> None:
    payload = _stub_input()
    conversation = ConversationState()
    parser = LLMResponseParser()
    context = ScenarioContext(payload=payload, conversation=conversation)

    def _prompt(_: ScenarioContext) -> str:
        return "prompt"

    def _handle(ctx: ScenarioContext, raw: Any) -> None:
        ctx.store("result", parser.parse(raw))

    dispatcher = FailingDispatcher()
    runner = ScenarioRunner(
        dispatcher,
        response_serializer=parser.serialize,
        retry_policy=RetryPolicy(max_attempts=2, retryable=(LLMDispatchError,)),
        sleeper=no_sleep,
    )

    class SingleScenario:
        def steps(self, _: ScenarioContext) -> Sequence[ScenarioStep]:
            return [ScenarioStep(name="single", prompt_factory=_prompt, response_handler=_handle)]

    with pytest.raises(LLMDispatchError):
        runner.run(context, scenario=SingleScenario())
    assert dispatcher.calls == 2


def test_state_repository_receives_snapshots() -> None:
    payload = _stub_input()
    conversation = ConversationState()
    parser = LLMResponseParser()
    context = ScenarioContext(payload=payload, conversation=conversation)
    repository = RecordingStateRepository(saved=[], cleared=[])

    def _prompt(_: ScenarioContext) -> str:
        return "prompt"

    def _handle(ctx: ScenarioContext, raw: Any) -> None:
        ctx.store("result", parser.parse(raw))

    dispatcher = TransientDispatcher()
    runner = ScenarioRunner(
        dispatcher,
        response_serializer=parser.serialize,
        retry_policy=RetryPolicy(max_attempts=3, retryable=(LLMDispatchError,)),
        sleeper=no_sleep,
        state_repository=repository,
    )

    class SingleScenario:
        def steps(self, _: ScenarioContext) -> Sequence[ScenarioStep]:
            return [ScenarioStep(name="single", prompt_factory=_prompt, response_handler=_handle)]

    runner.run(context, scenario=SingleScenario())

    assert repository.saved, "snapshots must be recorded"
    assert repository.cleared == [context.scenario_id]
    last_snapshot = repository.load(context.scenario_id)
    assert last_snapshot is not None
    assert last_snapshot.last_response_signals == ()


def test_context_restoration_from_snapshot() -> None:
    payload = _stub_input()
    conversation = ConversationState()
    context = ScenarioContext(payload=payload, conversation=conversation)
    context.record_signals([ResponseSignal(name="reuse_previous_payload")])
    snapshot = context.snapshot()

    restored = ScenarioContext.from_snapshot(snapshot)

    assert restored.scenario_id == context.scenario_id
    assert restored.conversation.messages == context.conversation.messages
    assert restored.last_response_signals == context.last_response_signals
    assert restored.response_signals
