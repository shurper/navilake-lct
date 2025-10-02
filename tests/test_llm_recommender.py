from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Mapping, Sequence
from uuid import UUID

import pytest

from navilake.application.dto import OptimizationInput, OptimizationOutput
from navilake.infrastructure.llm.config import LLMProviderConfig
from navilake.infrastructure.llm.conversation import ConversationState, LLMMessage
from navilake.infrastructure.llm.dispatchers import (
    DefaultLLMDispatcherFactory,
    LLMDispatchOptions,
    LLMDispatchResult,
    OpenAILLMDispatcher,
    StubLLMDispatcher,
)
from navilake.infrastructure.llm.optimization_scenarios import build_default_optimization_scenario
from navilake.infrastructure.llm.prompting import PromptBuilder, PromptContext
from navilake.infrastructure.llm.recommender import (
    SYSTEM_PROMPT,
    PromptedLLMProvider,
    build_tail_continuation_prompt_factory,
)
from navilake.infrastructure.llm.responses import LLMResponseParser, OptimizationOutputValidator
from navilake.infrastructure.llm.scenarios import ScenarioContext, ScenarioRunner
from navilake.infrastructure.llm.signals import ResponseSignalType
from navilake.infrastructure.llm.tracing import FileLLMTraceRecorderFactory


def _dummy_input() -> OptimizationInput:
    data: OptimizationInput = OptimizationInput.model_validate(
        {
            "url": "jdbc://example",
            "ddl": [
                {"statement": "CREATE TABLE quests.public.h_author (id INT)"},
            ],
            "queries": [
                {
                    "queryid": str(UUID(int=1)),
                    "query": "SELECT * FROM quests.public.h_author",
                    "runquantity": 1,
                },
                {
                    "queryid": str(UUID(int=2)),
                    "query": "SELECT id FROM quests.public.h_author WHERE id > 10",
                    "runquantity": 10,
                },
            ],
        }
    )
    return data


@pytest.fixture
def openai_stub(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    create_calls: list[dict[str, Any]] = []

    class DummyResponse:
        def __init__(self) -> None:
            self.choices = [
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="{}"),
                )
            ]

    class DummyChatCompletions:
        def create(self, **kwargs: Any) -> DummyResponse:
            create_calls.append(kwargs)
            return DummyResponse()

    class DummyOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.chat = SimpleNamespace(completions=DummyChatCompletions())

    class DummyResponseFormat:
        def __init__(self, *, type: str) -> None:
            self.type = type

    module = ModuleType("openai")
    setattr(module, "__path__", [])
    setattr(module, "OpenAI", DummyOpenAI)

    types_module = ModuleType("openai.types")
    setattr(types_module, "__path__", [])

    shared_module = ModuleType("openai.types.shared")
    setattr(shared_module, "ResponseFormatJSONObject", DummyResponseFormat)

    setattr(types_module, "shared", shared_module)
    setattr(module, "types", SimpleNamespace(shared=shared_module))

    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setitem(sys.modules, "openai.types", types_module)
    monkeypatch.setitem(sys.modules, "openai.types.shared", shared_module)

    return create_calls


def test_prompt_builder_renders_sorted_queries() -> None:
    data = _dummy_input()
    context = PromptContext(
        catalog="hive",
        target_schema="default",
        new_schema="optimized",
        prompt_version="v1",
        max_input_tokens=8_000,
    )
    builder = PromptBuilder.from_settings(template_path=None, context=context)
    prompt = builder.build(data)
    assert "CREATE TABLE quests.public.h_author" in prompt
    # runquantity=10 query should appear before runquantity=1
    idx_high = prompt.index(str(UUID(int=2)))
    idx_low = prompt.index(str(UUID(int=1)))
    assert idx_high < idx_low


def test_prompted_provider_stub_returns_expected_shape(tmp_path: Path) -> None:
    data = _dummy_input()
    config = LLMProviderConfig(
        provider="stub",
        prompt_template_path=None,
        followup_prompt_template_path=None,
        prompt_version="v1",
        max_input_tokens=80_000,
        response_model="stub-model",
        new_schema="optimized",
        catalog="hive",
        target_schema="default",
    )
    tracer_factory = FileLLMTraceRecorderFactory(enabled=True, directory=tmp_path, max_chars=20_000)
    provider = PromptedLLMProvider(config=config, tracer_factory=tracer_factory)
    result = provider.generate(data)

    assert result.ddl[0].statement == "CREATE SCHEMA IF NOT EXISTS quests.optimized"
    original_ids = {str(item.queryid) for item in data.queries}
    response_ids = {entry.queryid for entry in result.queries}
    assert response_ids == original_ids
    for entry in result.queries:
        assert entry.query.startswith("SELECT * FROM")

    trace_files = list(tmp_path.glob("*.json"))
    assert trace_files, "trace file must be generated for debugging"
    trace_payload = json.loads(trace_files[0].read_text(encoding="utf-8"))
    conversation_dump = json.loads(trace_payload["prompt"])
    assert len(conversation_dump) == 5
    user_messages = [item["content"] for item in conversation_dump if item["role"] == "user"]
    assert len(user_messages) == 2
    assert "Проверьте свой ответ" in user_messages[1]


def test_provider_retries_after_validation_error() -> None:
    data = _dummy_input()
    parser = LLMResponseParser()
    validator = OptimizationOutputValidator()
    config = LLMProviderConfig(
        provider="stub",
        prompt_template_path=None,
        followup_prompt_template_path=None,
        prompt_version="v1",
        max_input_tokens=80_000,
        response_model="stub-model",
        new_schema="optimized",
        catalog="quests",
        target_schema="public",
    )

    class RetryDispatcher(StubLLMDispatcher):
        def __init__(self) -> None:
            super().__init__(new_schema="optimized")
            self.calls: list[list[LLMMessage]] = []

        def dispatch(
            self,
            messages: Sequence[LLMMessage],
            payload: OptimizationInput,
            *,
            options: LLMDispatchOptions | None = None,
        ) -> LLMDispatchResult:
            self.calls.append(list(messages))
            call_no = len(self.calls)

            if call_no == 2:
                assert messages[-1].role == "user"
                assert "The first DDL statement must create a schema" in messages[-1].content
            if call_no == 3:
                assert messages[-1].role == "user"
                assert messages[-1].content.strip().startswith("Проверьте")

            response = super().dispatch(messages, payload, options=options)
            if call_no == 1:
                assert isinstance(response.content, Mapping)
                invalid = dict(response.content)
                ddl_statements = list(invalid.get("ddl", []))
                catalog = payload.catalog_schema.catalog
                ddl_statements.insert(
                    0,
                    {"statement": f"CREATE TABLE {catalog}.{self._new_schema}.tmp_table (id INT)"},
                )
                invalid["ddl"] = ddl_statements
                return LLMDispatchResult(content=invalid, finish_reason="stop")
            return response

    dispatcher = RetryDispatcher()
    provider = PromptedLLMProvider(
        config=config,
        dispatcher=dispatcher,
        response_parser=parser,
        output_validator=validator,
    )

    result = provider.generate(data)

    assert dispatcher.calls and len(dispatcher.calls) == 3
    assert result.ddl[0].statement.startswith("CREATE SCHEMA IF NOT EXISTS")


def test_provider_traces_invalid_response_before_retry() -> None:
    data = _dummy_input()
    parser = LLMResponseParser()
    config = LLMProviderConfig(
        provider="stub",
        prompt_template_path=None,
        followup_prompt_template_path=None,
        prompt_version="v1",
        max_input_tokens=80_000,
        response_model="stub-model",
        new_schema="optimized",
        catalog="quests",
        target_schema="public",
    )

    invalid_payload = {"ddl": "invalid"}

    class InvalidDispatcher(StubLLMDispatcher):
        def __init__(self) -> None:
            super().__init__(new_schema="optimized")

        def dispatch(
            self,
            messages: Sequence[LLMMessage],
            payload: OptimizationInput,
            *,
            options: LLMDispatchOptions | None = None,
        ) -> LLMDispatchResult:
            del messages, payload, options
            return LLMDispatchResult(content=dict(invalid_payload), finish_reason="stop")

    class RecordingTraceRecorder:
        def __init__(self) -> None:
            self.prompts: list[str] = []
            self.responses: list[str] = []
            self.results: list[Mapping[str, Any]] = []
            self.finalized: list[tuple[str, str | None]] = []

        def store_prompt(self, prompt: str) -> None:
            self.prompts.append(prompt)

        def store_response(self, response: str) -> None:
            self.responses.append(response)

        def store_result(self, result: Mapping[str, Any]) -> None:
            self.results.append(result)

        def finalize(self, *, status: str, error: str | None = None) -> None:
            self.finalized.append((status, error))

    class RecordingTraceRecorderFactory:
        def __init__(self, recorder: RecordingTraceRecorder) -> None:
            self._recorder = recorder

        def create(self, metadata: Mapping[str, Any] | None = None) -> RecordingTraceRecorder:
            del metadata
            return self._recorder

    recorder = RecordingTraceRecorder()
    provider = PromptedLLMProvider(
        config=config,
        dispatcher=InvalidDispatcher(),
        response_parser=parser,
        tracer_factory=RecordingTraceRecorderFactory(recorder),
    )

    with pytest.raises(RuntimeError):
        provider.generate(data)

    assert recorder.responses
    expected_serialized = parser.serialize(invalid_payload)
    assert recorder.responses[-1] == expected_serialized
    assert recorder.results and "validation_errors" in recorder.results[-1]
    assert "_incomplete_attempts" not in recorder.results[-1]
    assert recorder.finalized and recorder.finalized[-1][0] == "validation_error"


def test_provider_attaches_incomplete_attempts_on_success(tmp_path: Path) -> None:
    data = _dummy_input()
    parser = LLMResponseParser()
    config = LLMProviderConfig(
        provider="stub",
        prompt_template_path=None,
        followup_prompt_template_path=None,
        prompt_version="v1",
        max_input_tokens=80_000,
        response_model="stub-model",
        new_schema="optimized",
        catalog="quests",
        target_schema="public",
    )

    partial_payload = '{"status": "length"}'

    class LengthyDispatcher(StubLLMDispatcher):
        def __init__(self) -> None:
            super().__init__(new_schema="optimized")
            self.calls = 0
            self._attempts: list[Mapping[str, Any]] = []

        def dispatch(
            self,
            messages: Sequence[LLMMessage],
            payload: OptimizationInput,
            *,
            options: LLMDispatchOptions | None = None,
        ) -> LLMDispatchResult:
            self.calls += 1
            if self.calls == 1:
                self._attempts.append(
                    {
                        "attempt": 1,
                        "finish_reason": "length",
                        "duration_seconds": 1.25,
                        "content": partial_payload,
                    }
                )
                return LLMDispatchResult(content=partial_payload, finish_reason="length")
            return super().dispatch(messages, payload, options=options)

        def consume_incomplete_attempts(self) -> list[Mapping[str, Any]]:
            attempts = list(self._attempts)
            self._attempts.clear()
            return attempts

    tracer_factory = FileLLMTraceRecorderFactory(enabled=True, directory=tmp_path, max_chars=10_000)
    dispatcher = LengthyDispatcher()
    provider = PromptedLLMProvider(
        config=config,
        dispatcher=dispatcher,
        response_parser=parser,
        tracer_factory=tracer_factory,
    )

    result = provider.generate(data)

    assert dispatcher.calls == 3
    trace_files = list(tmp_path.glob("*.json"))
    assert trace_files, "trace entry must be written"
    trace_payload = json.loads(trace_files[0].read_text(encoding="utf-8"))
    assert "_failed_attempts" in trace_payload["result"]
    failed_attempts = trace_payload["result"]["_failed_attempts"]
    assert isinstance(failed_attempts, list)
    assert partial_payload in failed_attempts
    summaries = trace_payload["result"].get("_incomplete_attempts")
    assert summaries and summaries[0]["finish_reason"] == "length"
    assert summaries[0]["content_preview"].startswith("{")
    assert result.ddl
    conversation_dump = json.loads(trace_payload["prompt"])
    continuation_messages = [
        item["content"]
        for item in conversation_dump
        if item.get("role") == "user" and "прервал" in item.get("content", "")
    ]
    assert continuation_messages


def test_provider_traces_incomplete_attempts_on_provider_error() -> None:
    data = _dummy_input()
    parser = LLMResponseParser()
    config = LLMProviderConfig(
        provider="stub",
        prompt_template_path=None,
        followup_prompt_template_path=None,
        prompt_version="v1",
        max_input_tokens=80_000,
        response_model="stub-model",
        new_schema="optimized",
        catalog="quests",
        target_schema="public",
    )

    class IncompleteRecorderDispatcher(StubLLMDispatcher):
        def __init__(self) -> None:
            super().__init__(new_schema="optimized")
            self._attempts: list[Mapping[str, Any]] = [
                {
                    "attempt": 1,
                    "finish_reason": "length",
                    "duration_seconds": 2.0,
                    "content": '{"partial": true}',
                }
            ]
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
                del options
                return LLMDispatchResult(content='{"partial": true}', finish_reason="length")
            raise RuntimeError("LLM processing time budget exhausted before completion")

        def consume_incomplete_attempts(self) -> list[Mapping[str, Any]]:
            attempts = list(self._attempts)
            self._attempts.clear()
            return attempts

    class RecordingTraceRecorder:
        def __init__(self) -> None:
            self.prompts: list[str] = []
            self.responses: list[str] = []
            self.results: list[Mapping[str, Any]] = []
            self.finalized: list[tuple[str, str | None]] = []

        def store_prompt(self, prompt: str) -> None:
            self.prompts.append(prompt)

        def store_response(self, response: str) -> None:
            self.responses.append(response)

        def store_result(self, result: Mapping[str, Any]) -> None:
            self.results.append(result)

        def finalize(self, *, status: str, error: str | None = None) -> None:
            self.finalized.append((status, error))

    class RecordingTraceRecorderFactory:
        def __init__(self, recorder: RecordingTraceRecorder) -> None:
            self._recorder = recorder

        def create(self, metadata: Mapping[str, Any] | None = None) -> RecordingTraceRecorder:
            del metadata
            return self._recorder

    recorder = RecordingTraceRecorder()
    dispatcher = IncompleteRecorderDispatcher()
    provider = PromptedLLMProvider(
        config=config,
        dispatcher=dispatcher,
        response_parser=parser,
        tracer_factory=RecordingTraceRecorderFactory(recorder),
    )

    with pytest.raises(RuntimeError):
        provider.generate(data)

    assert dispatcher.calls == 2

    assert recorder.finalized and recorder.finalized[-1][0] == "provider_error"
    assert recorder.results
    payload = recorder.results[-1]
    failed_attempts = payload.get("_failed_attempts")
    assert isinstance(failed_attempts, list)
    assert '{"partial": true}' in failed_attempts
    summaries = payload.get("_incomplete_attempts")
    assert summaries and summaries[0]["finish_reason"] == "length"
    assert recorder.prompts
    recorded_conversation = json.loads(recorder.prompts[-1])
    assert any(
        msg.get("role") == "user" and "прервал" in msg.get("content", "")
        for msg in recorded_conversation
    )


def test_default_scenario_runs_two_steps() -> None:
    data = _dummy_input()
    parser = LLMResponseParser()
    context = PromptContext(
        catalog="quests",
        target_schema="public",
        new_schema="optimized",
        prompt_version="v1",
        max_input_tokens=80_000,
    )
    scenario = build_default_optimization_scenario(
        parser=parser,
        prompt_context=context,
        primary_template_path=None,
        followup_template_path=None,
    )

    class RecordingStubDispatcher(StubLLMDispatcher):
        def __init__(self) -> None:
            super().__init__(new_schema="optimized")
            self.calls: list[list[LLMMessage]] = []

        def dispatch(
            self,
            messages: Sequence[LLMMessage],
            payload: OptimizationInput,
            *,
            options: LLMDispatchOptions | None = None,
        ) -> LLMDispatchResult:
            self.calls.append(list(messages))
            return super().dispatch(messages, payload, options=options)

    dispatcher = RecordingStubDispatcher()
    runner = ScenarioRunner(dispatcher, response_serializer=parser.serialize)
    conversation = ConversationState()
    conversation.append(LLMMessage(role="system", content=SYSTEM_PROMPT))
    scenario_context = ScenarioContext(payload=data, conversation=conversation)

    scenario_context = runner.run(scenario_context, scenario)

    assert len(dispatcher.calls) == 2
    assert dispatcher.calls[1][-1].content.strip().startswith("Проверьте свой ответ")


def test_default_scenario_applies_step_settings() -> None:
    data = _dummy_input()
    parser = LLMResponseParser()
    config = LLMProviderConfig(
        provider="stub",
        prompt_template_path=None,
        followup_prompt_template_path=None,
        prompt_version="v1",
        max_input_tokens=80_000,
        response_model="stub-model",
        new_schema="optimized",
        catalog="quests",
        target_schema="public",
        scenario_step_settings={
            "initial": {"profile": "primary", "message_role": "system"},
            "followup": {"profile": "secondary", "reset_conversation": True},
        },
    )

    class RecordingDispatcher(StubLLMDispatcher):
        def __init__(self) -> None:
            super().__init__(new_schema="optimized")
            self.profiles: list[str | None] = []
            self.messages: list[list[LLMMessage]] = []

        def dispatch(
            self,
            messages: Sequence[LLMMessage],
            payload: OptimizationInput,
            *,
            options: LLMDispatchOptions | None = None,
        ) -> LLMDispatchResult:
            self.profiles.append(options.profile if options else None)
            self.messages.append(list(messages))
            return super().dispatch(messages, payload, options=options)

    dispatcher = RecordingDispatcher()
    provider = PromptedLLMProvider(
        config=config,
        dispatcher=dispatcher,
        response_parser=parser,
    )

    provider.generate(data)

    assert dispatcher.profiles[:2] == ["primary", "secondary"]
    assert dispatcher.messages[0][-1].role == "system"
    assert len(dispatcher.messages[1]) == 1
    assert dispatcher.messages[1][0].role == "user"


def test_step_settings_override_templates(tmp_path: Path) -> None:
    data = _dummy_input()
    parser = LLMResponseParser()

    initial_template = tmp_path / "initial.txt"
    initial_template.write_text("CustomInitial ${CATALOG}", encoding="utf-8")
    followup_template = tmp_path / "followup.txt"
    followup_template.write_text("CustomFollowup ${EXTRA_NOTE}", encoding="utf-8")

    config = LLMProviderConfig(
        provider="stub",
        prompt_template_path=None,
        followup_prompt_template_path=None,
        prompt_version="v1",
        max_input_tokens=80_000,
        response_model="stub-model",
        new_schema="optimized",
        catalog="quests",
        target_schema="public",
        scenario_step_settings={
            "initial": {"prompt_template_path": str(initial_template)},
            "followup": {
                "prompt_template_path": str(followup_template),
                "extra_variables": {"EXTRA_NOTE": "Hello"},
            },
        },
    )

    class RecordingDispatcher(StubLLMDispatcher):
        def __init__(self) -> None:
            super().__init__(new_schema="optimized")
            self.messages: list[list[LLMMessage]] = []

        def dispatch(
            self,
            messages: Sequence[LLMMessage],
            payload: OptimizationInput,
            *,
            options: LLMDispatchOptions | None = None,
        ) -> LLMDispatchResult:
            self.messages.append(list(messages))
            return super().dispatch(messages, payload, options=options)

    dispatcher = RecordingDispatcher()
    provider = PromptedLLMProvider(
        config=config,
        dispatcher=dispatcher,
        response_parser=parser,
    )

    provider.generate(data)

    assert dispatcher.messages
    initial_prompt = dispatcher.messages[0][-1].content
    followup_prompt = dispatcher.messages[1][-1].content
    assert "CustomInitial" in initial_prompt
    assert "quests" in initial_prompt  # ensure placeholders resolved
    assert "CustomFollowup" in followup_prompt
    assert "Hello" in followup_prompt


def test_scenario_records_failed_responses_on_validation_retry() -> None:
    data = _dummy_input()
    parser = LLMResponseParser()
    validator = OptimizationOutputValidator()
    context = PromptContext(
        catalog="quests",
        target_schema="public",
        new_schema="optimized",
        prompt_version="v1",
        max_input_tokens=80_000,
    )
    scenario = build_default_optimization_scenario(
        parser=parser,
        prompt_context=context,
        primary_template_path=None,
        followup_template_path=None,
    )

    class RecordingRetryDispatcher(StubLLMDispatcher):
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
            response = super().dispatch(messages, payload, options=options)
            if self.calls == 1:
                assert isinstance(response.content, Mapping)
                invalid = dict(response.content)
                ddl_statements = list(invalid.get("ddl", []))
                catalog = payload.catalog_schema.catalog
                ddl_statements.insert(
                    0,
                    {"statement": f"CREATE TABLE {catalog}.{self._new_schema}.tmp_table (id INT)"},
                )
                invalid["ddl"] = ddl_statements
                return LLMDispatchResult(content=invalid, finish_reason="stop")
            return response

    dispatcher = RecordingRetryDispatcher()
    runner = ScenarioRunner(
        dispatcher,
        response_serializer=parser.serialize,
        output_validator=validator.validate,
    )
    conversation = ConversationState()
    conversation.append(LLMMessage(role="system", content=SYSTEM_PROMPT))
    scenario_context = ScenarioContext(payload=data, conversation=conversation)

    scenario_context = runner.run(scenario_context, scenario)

    assert dispatcher.calls == 3
    assert scenario_context.failed_serialized_responses
    failed_payload = scenario_context.failed_serialized_responses[0]
    assert "tmp_table" in failed_payload
    assert scenario_context.retrieve("current_output") is not None


def test_scenario_reuses_previous_payload_signal() -> None:
    data = _dummy_input()
    parser = LLMResponseParser()
    context = PromptContext(
        catalog="quests",
        target_schema="public",
        new_schema="optimized",
        prompt_version="v1",
        max_input_tokens=80_000,
    )
    scenario = build_default_optimization_scenario(
        parser=parser,
        prompt_context=context,
        primary_template_path=None,
        followup_template_path=None,
    )

    class ReuseDispatcher(StubLLMDispatcher):
        def __init__(self) -> None:
            super().__init__(new_schema="optimized")
            self.calls: list[list[LLMMessage]] = []
            self.first_payload: Mapping[str, Any] | None = None

        def dispatch(
            self,
            messages: Sequence[LLMMessage],
            payload: OptimizationInput,
            *,
            options: LLMDispatchOptions | None = None,
        ) -> LLMDispatchResult:
            self.calls.append(list(messages))
            call_no = len(self.calls)
            if call_no == 1:
                response = super().dispatch(messages, payload, options=options)
                assert isinstance(response.content, Mapping)
                self.first_payload = dict(response.content)
                return response
            return LLMDispatchResult(
                content='[[SIGNAL reuse_previous_payload {"reason": "unchanged"}]]',
                finish_reason="stop",
            )

    dispatcher = ReuseDispatcher()
    runner = ScenarioRunner(dispatcher, response_serializer=parser.serialize)
    conversation = ConversationState()
    conversation.append(LLMMessage(role="system", content=SYSTEM_PROMPT))
    scenario_context = ScenarioContext(payload=data, conversation=conversation)

    scenario_context = runner.run(scenario_context, scenario)

    assert len(dispatcher.calls) == 2
    assert scenario_context.has_signal(ResponseSignalType.REUSE_PREVIOUS_PAYLOAD)
    assert scenario_context.last_raw_response == dispatcher.first_payload
    assert scenario_context.last_serialized_response == parser.serialize(dispatcher.first_payload)
    assert scenario_context.last_response_signals
    assert scenario_context.last_response_signals[0].payload == {"reason": "unchanged"}
    assert len(conversation.messages) == 5

    initial = scenario_context.retrieve("initial_output")
    followup = scenario_context.retrieve("followup_output")
    assert isinstance(initial, OptimizationOutput)
    assert isinstance(followup, OptimizationOutput)
    assert scenario_context.retrieve("current_output") is followup
    outputs = scenario_context.retrieve("outputs")
    assert isinstance(outputs, list)
    assert len(outputs) == 2


def test_provider_uses_custom_continuation_prompt(tmp_path: Path) -> None:
    data = _dummy_input()
    parser = LLMResponseParser()
    tail_factory = build_tail_continuation_prompt_factory(tail_length=5)
    config = LLMProviderConfig(
        provider="stub",
        prompt_template_path=None,
        followup_prompt_template_path=None,
        prompt_version="v1",
        max_input_tokens=80_000,
        response_model="stub-model",
        new_schema="optimized",
        catalog="quests",
        target_schema="public",
    )

    partial_payload = '{"status": "length"}'

    class TwoStepDispatcher(StubLLMDispatcher):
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
                return LLMDispatchResult(content=partial_payload, finish_reason="length")
            return super().dispatch(messages, payload, options=options)

    tracer_factory = FileLLMTraceRecorderFactory(enabled=True, directory=tmp_path, max_chars=10_000)
    dispatcher = TwoStepDispatcher()
    provider = PromptedLLMProvider(
        config=config,
        dispatcher=dispatcher,
        response_parser=parser,
        tracer_factory=tracer_factory,
        continuation_prompt_factory=tail_factory,
    )

    provider.generate(data)

    trace_files = list(tmp_path.glob("*.json"))
    assert trace_files
    trace_payload = json.loads(trace_files[0].read_text(encoding="utf-8"))
    conversation_dump = json.loads(trace_payload["prompt"])
    tail = partial_payload[-5:]
    continuation_messages = [
        item["content"]
        for item in conversation_dump
        if item["role"] == "user" and tail in item["content"]
    ]
    assert continuation_messages
    assert tail in continuation_messages[-1]


def test_dispatcher_factory_returns_stub() -> None:
    config = LLMProviderConfig(
        provider="stub",
        prompt_template_path=None,
        followup_prompt_template_path=None,
        prompt_version="v1",
        max_input_tokens=80_000,
        response_model="stub-model",
        new_schema="optimized",
        catalog="hive",
        target_schema="default",
    )
    factory = DefaultLLMDispatcherFactory()
    dispatcher = factory.create(config)

    assert isinstance(dispatcher, StubLLMDispatcher)


def test_openai_dispatcher_applies_profiles_and_options(openai_stub: list[dict[str, Any]]) -> None:
    dispatcher = OpenAILLMDispatcher(
        api_key="test",
        api_base="https://example",
        model="base-model",
        temperature=0.1,
        max_tokens=128,
        max_processing_minutes=1.0,
        profiles={
            "review": {"model": "review-model", "temperature": 0.7, "max_tokens": 256},
        },
    )

    messages = [LLMMessage(role="user", content="hi")]
    payload = _dummy_input()
    result = dispatcher.dispatch(
        messages,
        payload,
        options=LLMDispatchOptions(
            profile="review", parameters={"max_tokens": 42, "extra_param": "value"}
        ),
    )

    assert isinstance(result.content, str)
    assert openai_stub and len(openai_stub) == 1
    call = openai_stub[0]
    assert call["model"] == "review-model"
    assert call["temperature"] == 0.7
    assert call["max_tokens"] == 42
    assert call["extra_param"] == "value"
    message_payload = call["messages"]
    assert isinstance(message_payload, list)
    assert message_payload[-1] == {"role": "user", "content": "hi"}
    response_format = call["response_format"]
    assert hasattr(response_format, "type")
    assert response_format.type == "json_object"


def test_openai_dispatcher_rejects_unknown_profile(openai_stub: list[dict[str, Any]]) -> None:
    dispatcher = OpenAILLMDispatcher(
        api_key="test",
        api_base=None,
        model="base-model",
        temperature=0.0,
        max_tokens=128,
        max_processing_minutes=1.0,
        profiles={},
    )

    messages = [LLMMessage(role="user", content="hi")]
    payload = _dummy_input()
    with pytest.raises(RuntimeError):
        dispatcher.dispatch(messages, payload, options=LLMDispatchOptions(profile="missing"))
    assert not openai_stub


def test_dispatcher_factory_rejects_unknown_provider() -> None:
    config = LLMProviderConfig(
        provider="unknown",
        prompt_template_path=None,
        followup_prompt_template_path=None,
        prompt_version="v1",
        max_input_tokens=80_000,
        response_model="stub-model",
        new_schema="optimized",
        catalog="hive",
        target_schema="default",
    )
    factory = DefaultLLMDispatcherFactory()

    with pytest.raises(RuntimeError):
        factory.create(config)


def test_response_parser_handles_various_payloads() -> None:
    parser = LLMResponseParser()
    raw_dict: dict[str, list[object]] = {"ddl": [], "migrations": [], "queries": []}
    parsed = parser.parse(raw_dict)

    assert isinstance(parsed, OptimizationOutput)
    assert parser.serialize(raw_dict).startswith("{")


def test_output_validator_requires_schema_first() -> None:
    parser = LLMResponseParser()
    validator = OptimizationOutputValidator()
    payload = _dummy_input()
    invalid = parser.parse({"ddl": [], "migrations": [], "queries": []})

    with pytest.raises(ValueError):
        validator.validate(payload, invalid)
