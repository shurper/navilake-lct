from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic, sleep
from typing import Any, Callable, Mapping, Protocol, Sequence
from uuid import uuid4

from ...application.dto import OptimizationInput, OptimizationOutput
from .conversation import ConversationState, LLMMessage, MessageRole
from .dispatchers import (
    LLMDispatcher,
    LLMDispatchError,
    LLMDispatchOptions,
    LLMDispatchResult,
)
from .resilience import RetryPolicy, Sleeper
from .signals import (
    ParsedResponse,
    ResponseSignal,
    ResponseSignalParser,
    ResponseSignalType,
    find_signal,
)

RawLLMResponse = str | Mapping[str, Any] | Any


ResponseHandler = Callable[["ScenarioContext", RawLLMResponse], None]
PromptFactory = Callable[["ScenarioContext"], str]
ContinuationPromptFactory = Callable[["ScenarioContext"], str]
DispatchOptionsFactory = Callable[["ScenarioContext"], LLMDispatchOptions | None]

_DEFAULT_CONTINUATION_PROMPT = "Внимание: в предыдущем сообщении ваш ответ прервался из-за ограничения по длине. Пожалуйста, продолжите с того места, где остановились. Не переписывайте ответ целиком, а продолжайте с места разрыва. Я сам соединю всё воедино после вашего ответа."


@dataclass(slots=True)
class ScenarioStep:
    """Single interaction step within a multi-step LLM scenario."""

    name: str
    prompt_factory: PromptFactory
    response_handler: ResponseHandler
    message_role: MessageRole = "user"
    reset_conversation: bool = False
    dispatch_options_factory: DispatchOptionsFactory | None = None


@dataclass(slots=True)
class ScenarioSnapshot:
    """Serializable snapshot of a scenario context."""

    scenario_id: str
    payload: OptimizationInput
    conversation: tuple[LLMMessage, ...]
    data: dict[str, Any]
    last_raw_response: RawLLMResponse | None
    last_serialized_response: str | None
    last_response_signals: tuple[ResponseSignal, ...]
    failed_serialized_responses: tuple[str, ...] = ()


class ScenarioStateRepository(Protocol):
    """Persistence boundary for scenario progress."""

    def save(self, snapshot: ScenarioSnapshot) -> None: ...

    def load(self, scenario_id: str) -> ScenarioSnapshot | None: ...

    def clear(self, scenario_id: str) -> None: ...


class NullScenarioStateRepository(ScenarioStateRepository):
    """No-op scenario state persistence."""

    def save(self, snapshot: ScenarioSnapshot) -> None:  # noqa: D401 - no-op
        del snapshot

    def load(self, scenario_id: str) -> ScenarioSnapshot | None:  # noqa: D401
        del scenario_id
        return None

    def clear(self, scenario_id: str) -> None:  # noqa: D401 - no-op
        del scenario_id


@dataclass(slots=True)
class ScenarioContext:
    """Holds mutable state shared across scenario steps."""

    payload: OptimizationInput
    conversation: ConversationState
    scenario_id: str = field(default_factory=lambda: uuid4().hex)
    data: dict[str, Any] = field(default_factory=dict)
    last_raw_response: RawLLMResponse | None = None
    last_serialized_response: str | None = None
    response_signals: list[ResponseSignal] = field(default_factory=list)
    last_response_signals: tuple[ResponseSignal, ...] = field(default_factory=tuple)
    failed_serialized_responses: list[str] = field(default_factory=list)

    def store(self, key: str, value: Any) -> None:
        self.data[key] = value

    def retrieve(self, key: str, default: Any | None = None) -> Any | None:
        return self.data.get(key, default)

    def record_signals(self, signals: Sequence[ResponseSignal]) -> None:
        self.last_response_signals = tuple(signals)
        if signals:
            self.response_signals.extend(signals)

    def has_signal(self, signal_type: ResponseSignalType | str) -> bool:
        return find_signal(self.last_response_signals, signal_type) is not None

    def record_failed_response(self, serialized: str | None) -> None:
        if serialized:
            self.failed_serialized_responses.append(serialized)

    def snapshot(self) -> ScenarioSnapshot:
        return ScenarioSnapshot(
            scenario_id=self.scenario_id,
            payload=self.payload,
            conversation=tuple(self.conversation.messages),
            data=dict(self.data),
            last_raw_response=self.last_raw_response,
            last_serialized_response=self.last_serialized_response,
            last_response_signals=self.last_response_signals,
            failed_serialized_responses=tuple(self.failed_serialized_responses),
        )

    @classmethod
    def from_snapshot(cls, snapshot: ScenarioSnapshot) -> "ScenarioContext":
        conversation = ConversationState()
        conversation.extend(snapshot.conversation)
        context = cls(
            payload=snapshot.payload,
            conversation=conversation,
            scenario_id=snapshot.scenario_id,
            data=dict(snapshot.data),
            last_raw_response=snapshot.last_raw_response,
            last_serialized_response=snapshot.last_serialized_response,
            failed_serialized_responses=list(snapshot.failed_serialized_responses),
        )
        context.last_response_signals = snapshot.last_response_signals
        if snapshot.last_response_signals:
            context.response_signals.extend(snapshot.last_response_signals)
        return context


class Scenario(Protocol):
    """Produces a sequence of steps for an interaction."""

    def steps(self, context: ScenarioContext) -> Sequence[ScenarioStep]: ...


class ScenarioRunner:
    """Executes steps of an LLM interaction scenario."""

    def __init__(
        self,
        dispatcher: LLMDispatcher,
        *,
        response_serializer: Callable[[RawLLMResponse], str],
        output_validator: Callable[[OptimizationInput, OptimizationOutput], None] | None = None,
        max_processing_seconds: float | None = None,
        clock: Callable[[], float] = monotonic,
        signal_parser: ResponseSignalParser | None = None,
        retry_policy: RetryPolicy | None = None,
        sleeper: Sleeper | None = None,
        state_repository: ScenarioStateRepository | None = None,
        continuation_prompt_factory: ContinuationPromptFactory | None = None,
    ) -> None:
        self._dispatcher = dispatcher
        self._serialize = response_serializer
        self._validate = output_validator
        self._max_seconds = (
            max_processing_seconds
            if max_processing_seconds and max_processing_seconds > 0
            else None
        )
        self._clock = clock
        self._signal_parser = signal_parser or ResponseSignalParser()
        self._retry_policy = retry_policy or RetryPolicy(
            retryable=(LLMDispatchError, TimeoutError, ConnectionError)
        )
        self._sleep = sleeper or sleep
        self._state_repository = state_repository or NullScenarioStateRepository()
        self._continuation_prompt_factory = continuation_prompt_factory

    def _continuation_prompt(self, context: ScenarioContext) -> str:
        if self._continuation_prompt_factory is not None:
            return self._continuation_prompt_factory(context)
        return _DEFAULT_CONTINUATION_PROMPT

    def run(self, context: ScenarioContext, scenario: Scenario) -> ScenarioContext:
        deadline = None
        if self._max_seconds is not None:
            deadline = self._clock() + self._max_seconds

        completed_successfully = False
        try:
            for step in scenario.steps(context):
                prompt_sent = False

                while True:
                    if deadline is not None and self._clock() >= deadline:
                        raise RuntimeError("Scenario processing time budget exhausted")

                    if not prompt_sent:
                        if step.reset_conversation:
                            context.conversation.clear()

                        prompt = step.prompt_factory(context)
                        context.conversation.append(
                            LLMMessage(role=step.message_role, content=prompt)
                        )
                        self._state_repository.save(context.snapshot())
                        prompt_sent = True

                    previous_raw = context.last_raw_response
                    previous_serialized = context.last_serialized_response

                    attempt = 0
                    while True:
                        attempt += 1
                        try:
                            options = None
                            if step.dispatch_options_factory is not None:
                                options = step.dispatch_options_factory(context)
                            dispatch_result: LLMDispatchResult = self._dispatcher.dispatch(
                                context.conversation.messages,
                                context.payload,
                                options=options,
                            )
                            break
                        except Exception as exc:  # noqa: BLE001 - re-raise after retries
                            if not self._retry_policy.should_retry(attempt, exc):
                                raise

                            delay = self._retry_policy.next_delay(attempt)
                            if deadline is not None and self._clock() + delay >= deadline:
                                raise
                            self._sleep(delay)
                            continue

                    raw_response = dispatch_result.content
                    serialized = self._serialize(raw_response)
                    parsed: ParsedResponse = self._signal_parser.parse(serialized)
                    assistant_message = LLMMessage(role="assistant", content=parsed.text)
                    context.conversation.append(assistant_message)
                    context.record_signals(parsed.signals)
                    context.last_raw_response = raw_response
                    context.last_serialized_response = parsed.text
                    self._state_repository.save(context.snapshot())

                    if dispatch_result.finish_reason != "stop":
                        context.record_failed_response(parsed.text)
                        continuation_message = self._continuation_prompt(context)
                        context.conversation.append(
                            LLMMessage(role="user", content=continuation_message)
                        )
                        self._state_repository.save(context.snapshot())
                        continue

                    effective_raw: RawLLMResponse = raw_response
                    effective_serialized = parsed.text

                    reuse_previous = context.has_signal(ResponseSignalType.REUSE_PREVIOUS_PAYLOAD)
                    if reuse_previous and previous_raw is not None:
                        effective_raw = previous_raw
                        effective_serialized = previous_serialized or effective_serialized

                    context.last_raw_response = effective_raw
                    context.last_serialized_response = effective_serialized

                    step.response_handler(context, effective_raw)

                    self._state_repository.save(context.snapshot())

                    if self._validate is None:
                        break

                    candidate = context.retrieve("current_output")
                    if not isinstance(candidate, OptimizationOutput):
                        break

                    try:
                        self._validate(context.payload, candidate)
                        break
                    except ValueError as exc:
                        context.record_failed_response(context.last_serialized_response)
                        context.store("last_validation_error", str(exc))
                        context.conversation.append(LLMMessage(role="user", content=str(exc)))
                        self._state_repository.save(context.snapshot())

            completed_successfully = True
            return context
        finally:
            if completed_successfully:
                self._state_repository.clear(context.scenario_id)


__all__ = [
    "ContinuationPromptFactory",
    "DispatchOptionsFactory",
    "PromptFactory",
    "RawLLMResponse",
    "ResponseHandler",
    "Scenario",
    "ScenarioContext",
    "ScenarioRunner",
    "ScenarioSnapshot",
    "ScenarioStateRepository",
    "ScenarioStep",
    "NullScenarioStateRepository",
]
