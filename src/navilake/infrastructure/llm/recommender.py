from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from importlib import resources
from string import Template
from typing import Mapping, Sequence, cast

from pydantic import ValidationError

from ...application.dto import OptimizationInput, OptimizationOutput
from ...application.ports.llm import LLMProvider, LLMTraceRecorder, LLMTraceRecorderFactory
from ...domain.services import CatalogSchemaDetectionError
from .config import LLMProviderConfig
from .conversation import ConversationState, LLMMessage
from .dispatchers import DefaultLLMDispatcherFactory, LLMDispatcher, LLMDispatcherFactory
from .optimization_scenarios import build_default_optimization_scenario
from .prompting import PromptContext, load_template_text
from .resilience import RetryPolicy, Sleeper
from .responses import LLMResponseParser, OptimizationOutputValidator
from .scenarios import (
    ContinuationPromptFactory,
    NullScenarioStateRepository,
    Scenario,
    ScenarioContext,
    ScenarioRunner,
    ScenarioStateRepository,
)
from .tracing import NullLLMTraceRecorderFactory

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = "You are a helpful assistant that returns JSON."
_FAILED_RESPONSE_PREVIEW_LIMIT = 2_000
_DEFAULT_CONTINUATION_TEMPLATE = (
    "navilake.infrastructure.llm.templates",
    "continuation_prompt.txt",
)


def _preview_text(value: str, *, limit: int = _FAILED_RESPONSE_PREVIEW_LIMIT) -> str:
    if limit <= 0 or len(value) <= limit:
        return value
    return value[:limit] + f"...<truncated {len(value) - limit} chars>"


def _serialize_conversation(conversation: ConversationState) -> str:
    messages = [
        {"role": message.role, "content": message.content} for message in conversation.messages
    ]
    return json.dumps(messages, ensure_ascii=False, indent=2)


@dataclass(slots=True)
class InvocationContext:
    catalog: str
    target_schema: str
    tracer: LLMTraceRecorder


class InvocationMetadataBuilder:
    def __init__(self, config: LLMProviderConfig) -> None:
        self._config = config

    def build(
        self, payload: OptimizationInput, tracer_factory: LLMTraceRecorderFactory
    ) -> InvocationContext:
        metadata = self._base_metadata(
            payload,
            catalog=self._config.catalog,
            target_schema=self._config.target_schema,
        )
        try:
            catalog_schema = payload.catalog_schema
        except CatalogSchemaDetectionError as exc:
            tracer = tracer_factory.create(metadata=metadata)
            tracer.finalize(status="catalog_detection_error", error=str(exc))
            raise RuntimeError("Failed to infer catalog and schema from payload DDL") from exc

        metadata = dict(metadata)
        metadata["catalog"] = catalog_schema.catalog
        metadata["target_schema"] = catalog_schema.schema
        tracer = tracer_factory.create(metadata=metadata)
        return InvocationContext(
            catalog=catalog_schema.catalog,
            target_schema=catalog_schema.schema,
            tracer=tracer,
        )

    def _base_metadata(
        self, payload: OptimizationInput, *, catalog: str, target_schema: str
    ) -> dict[str, object]:
        return {
            "provider": self._config.provider,
            "model": self._config.response_model,
            "prompt_version": self._config.prompt_version,
            "catalog": catalog,
            "target_schema": target_schema,
            "new_schema": self._config.new_schema,
            "query_count": len(payload.queries),
            "ddl_count": len(payload.ddl),
            "payload_url": payload.url,
        }


@dataclass(slots=True)
class ScenarioPreparationResult:
    conversation: ConversationState
    context: ScenarioContext
    scenario: Scenario


class OptimizationScenarioPreparer:
    def __init__(
        self,
        config: LLMProviderConfig,
        response_parser: LLMResponseParser,
    ) -> None:
        self._config = config
        self._response_parser = response_parser

    def prepare(
        self, payload: OptimizationInput, invocation: InvocationContext
    ) -> ScenarioPreparationResult:
        prompt_context = PromptContext(
            catalog=invocation.catalog,
            target_schema=invocation.target_schema,
            new_schema=self._config.new_schema,
            prompt_version=self._config.prompt_version,
            max_input_tokens=self._config.max_input_tokens,
        )
        conversation = ConversationState()
        conversation.append(LLMMessage(role="system", content=SYSTEM_PROMPT))
        scenario_context = ScenarioContext(payload=payload, conversation=conversation)
        try:
            scenario = build_default_optimization_scenario(
                parser=self._response_parser,
                prompt_context=prompt_context,
                primary_template_path=self._config.prompt_template_path,
                followup_template_path=self._config.followup_prompt_template_path,
                scenario_step_settings=self._config.scenario_step_settings,
            )
        except Exception as exc:  # noqa: BLE001 - prompt construction failure
            invocation.tracer.store_prompt(_serialize_conversation(conversation))
            invocation.tracer.finalize(status="prompt_error", error=str(exc))
            raise

        return ScenarioPreparationResult(
            conversation=conversation,
            context=scenario_context,
            scenario=scenario,
        )


class ScenarioExecutor:
    def __init__(
        self,
        dispatcher: LLMDispatcher,
        response_parser: LLMResponseParser,
        output_validator: OptimizationOutputValidator,
        *,
        max_processing_minutes: float | None,
        retry_policy: RetryPolicy | None = None,
        sleeper: Sleeper | None = None,
        state_repository: ScenarioStateRepository | None = None,
        continuation_prompt_factory: ContinuationPromptFactory | None = None,
    ) -> None:
        repository = state_repository or NullScenarioStateRepository()
        self._dispatcher = dispatcher
        self._response_parser = response_parser
        self._output_validator = output_validator
        max_processing_seconds = (
            max_processing_minutes * 60
            if max_processing_minutes and max_processing_minutes > 0
            else None
        )
        self._runner = ScenarioRunner(
            dispatcher,
            response_serializer=self._response_parser.serialize,
            output_validator=self._output_validator.validate,
            max_processing_seconds=max_processing_seconds,
            retry_policy=retry_policy,
            sleeper=sleeper,
            state_repository=repository,
            continuation_prompt_factory=continuation_prompt_factory,
        )

    def execute(
        self,
        payload: OptimizationInput,
        artifacts: ScenarioPreparationResult,
        invocation: InvocationContext,
    ) -> OptimizationOutput:
        context = artifacts.context
        conversation = artifacts.conversation
        try:
            context = self._runner.run(context, artifacts.scenario)
        except ValidationError as exc:
            attempt_summaries = self._ingest_incomplete_attempts(context)
            self._handle_validation_error(
                exc,
                invocation,
                context,
                conversation,
                attempt_summaries,
            )
        except Exception as exc:  # noqa: BLE001 - provider failure
            attempt_summaries = self._ingest_incomplete_attempts(context)
            self._handle_provider_failure(
                exc,
                invocation,
                context,
                conversation,
                attempt_summaries,
            )
        attempt_summaries = self._ingest_incomplete_attempts(context)
        return self._handle_success(
            payload,
            invocation,
            context,
            conversation,
            attempt_summaries,
        )

    def _ingest_incomplete_attempts(self, context: ScenarioContext) -> list[dict[str, object]]:
        attempts = self._consume_incomplete_attempts()
        if not attempts:
            return []
        for attempt in attempts:
            content = str(attempt.get("content", ""))
            if content:
                context.record_failed_response(content)
        return self._summarize_attempts(attempts)

    def _consume_incomplete_attempts(self) -> list[dict[str, object]]:
        consumer = getattr(self._dispatcher, "consume_incomplete_attempts", None)
        if not callable(consumer):
            return []
        attempts = consumer()
        if not attempts:
            return []
        normalized: list[dict[str, object]] = []
        for attempt in attempts:
            if isinstance(attempt, Mapping):
                normalized.append(dict(attempt))
            else:
                normalized.append({"content": str(attempt)})
        return normalized

    def _summarize_attempts(
        self, attempts: Sequence[Mapping[str, object]]
    ) -> list[dict[str, object]]:
        summaries: list[dict[str, object]] = []
        for attempt in attempts:
            content = str(attempt.get("content", ""))
            summary: dict[str, object] = {}
            if "attempt" in attempt:
                summary["attempt"] = attempt["attempt"]
            if "finish_reason" in attempt:
                summary["finish_reason"] = attempt["finish_reason"]
            if "duration_seconds" in attempt:
                summary["duration_seconds"] = attempt["duration_seconds"]
            if content:
                summary["content_preview"] = _preview_text(content)
            summaries.append(summary)
        return summaries

    def _handle_validation_error(
        self,
        exc: ValidationError,
        invocation: InvocationContext,
        context: ScenarioContext,
        conversation: ConversationState,
        attempt_summaries: list[dict[str, object]],
    ) -> None:
        failed_serialized = context.last_serialized_response
        if failed_serialized:
            context.record_failed_response(failed_serialized)
        log_extra: dict[str, object] = {"errors": exc.errors()}
        if failed_serialized:
            log_extra["response_preview"] = _preview_text(failed_serialized)
        logger.error("LLM returned invalid JSON", extra=log_extra)
        invocation.tracer.store_prompt(_serialize_conversation(conversation))
        serialized_errors = self._response_parser.serialize(exc.errors())
        if failed_serialized:
            invocation.tracer.store_response(failed_serialized)
        else:
            invocation.tracer.store_response(serialized_errors)
        trace_result: dict[str, object] = {"validation_errors": exc.errors()}
        if context.failed_serialized_responses:
            trace_result["_failed_attempts"] = list(context.failed_serialized_responses)
        if attempt_summaries:
            trace_result["_incomplete_attempts"] = attempt_summaries
        invocation.tracer.store_result(trace_result)
        invocation.tracer.finalize(status="validation_error", error=serialized_errors)
        raise RuntimeError("LLM response validation failed") from exc

    def _handle_provider_failure(
        self,
        exc: Exception,
        invocation: InvocationContext,
        context: ScenarioContext,
        conversation: ConversationState,
        attempt_summaries: list[dict[str, object]],
    ) -> None:
        invocation.tracer.store_prompt(_serialize_conversation(conversation))
        if context.last_serialized_response:
            invocation.tracer.store_response(context.last_serialized_response)
        trace_payload: dict[str, object] = {}
        if context.failed_serialized_responses:
            trace_payload["_failed_attempts"] = list(context.failed_serialized_responses)
        if attempt_summaries:
            trace_payload["_incomplete_attempts"] = attempt_summaries
        if trace_payload:
            invocation.tracer.store_result(trace_payload)
        invocation.tracer.finalize(status="provider_error", error=str(exc))
        raise

    def _handle_success(
        self,
        payload: OptimizationInput,
        invocation: InvocationContext,
        context: ScenarioContext,
        conversation: ConversationState,
        attempt_summaries: list[dict[str, object]],
    ) -> OptimizationOutput:
        invocation.tracer.store_prompt(_serialize_conversation(conversation))
        if context.last_serialized_response is not None:
            invocation.tracer.store_response(context.last_serialized_response)
        output = cast(OptimizationOutput | None, context.retrieve("current_output"))
        if output is None:
            invocation.tracer.finalize(status="scenario_error", error="Scenario produced no output")
            raise RuntimeError("Scenario produced no optimization output")
        try:
            self._output_validator.validate(payload, output)
        except ValueError as exc:
            self._handle_post_validation_error(exc, invocation, context, output)
        result_mapping = output.model_dump()
        if context.failed_serialized_responses or attempt_summaries:
            trace_payload = dict(result_mapping)
            if context.failed_serialized_responses:
                trace_payload["_failed_attempts"] = list(context.failed_serialized_responses)
            if attempt_summaries:
                trace_payload["_incomplete_attempts"] = attempt_summaries
            invocation.tracer.store_result(trace_payload)
        else:
            invocation.tracer.store_result(result_mapping)
        invocation.tracer.finalize(status="ok", error=None)
        return output

    def _handle_post_validation_error(
        self,
        exc: ValueError,
        invocation: InvocationContext,
        context: ScenarioContext,
        output: OptimizationOutput,
    ) -> None:
        failed_attempts = list(context.failed_serialized_responses)
        if context.last_serialized_response:
            failed_attempts.append(context.last_serialized_response)
            invocation.tracer.store_response(context.last_serialized_response)
        failure_trace: dict[str, object] = {"output": output.model_dump()}
        if failed_attempts:
            failure_trace["_failed_attempts"] = failed_attempts
        invocation.tracer.store_result(failure_trace)
        invocation.tracer.finalize(status="post_validation_error", error=str(exc))
        raise


def build_tail_continuation_prompt_factory(
    *, tail_length: int = 20, template_path: str | None = None
) -> ContinuationPromptFactory:
    """Create continuation prompt factory rendered from template."""

    if template_path:
        template_text = load_template_text(template_path)
    else:
        package, resource_name = _DEFAULT_CONTINUATION_TEMPLATE
        template_text = resources.files(package).joinpath(resource_name).read_text(encoding="utf-8")

    def _factory(context: ScenarioContext) -> str:
        last_slice = (context.last_serialized_response or "")[-tail_length:]
        return Template(template_text).safe_substitute(
            LAST_LLM_MESSAGE_END=last_slice,
            TAIL_LENGTH=str(tail_length),
        )

    return _factory


class PromptedLLMProvider(LLMProvider):
    def __init__(
        self,
        config: LLMProviderConfig,
        *,
        tracer_factory: LLMTraceRecorderFactory | None = None,
        dispatcher: LLMDispatcher | None = None,
        dispatcher_factory: LLMDispatcherFactory | None = None,
        response_parser: LLMResponseParser | None = None,
        output_validator: OptimizationOutputValidator | None = None,
        retry_policy: RetryPolicy | None = None,
        sleeper: Sleeper | None = None,
        state_repository: ScenarioStateRepository | None = None,
        continuation_prompt_factory: ContinuationPromptFactory | None = None,
        scenario_preparer: OptimizationScenarioPreparer | None = None,
        scenario_executor: ScenarioExecutor | None = None,
    ) -> None:
        self._config = config
        self._tracer_factory = tracer_factory or NullLLMTraceRecorderFactory()
        factory = dispatcher_factory or DefaultLLMDispatcherFactory()
        self._dispatcher = dispatcher or factory.create(config)
        self._response_parser = response_parser or LLMResponseParser()
        self._output_validator = output_validator or OptimizationOutputValidator()
        self._retry_policy = retry_policy
        self._sleeper = sleeper
        self._state_repository = state_repository or NullScenarioStateRepository()
        self._continuation_prompt_factory = continuation_prompt_factory
        self._metadata_builder = InvocationMetadataBuilder(config)
        self._scenario_preparer = scenario_preparer or OptimizationScenarioPreparer(
            config, self._response_parser
        )
        self._scenario_executor = scenario_executor or ScenarioExecutor(
            dispatcher=self._dispatcher,
            response_parser=self._response_parser,
            output_validator=self._output_validator,
            max_processing_minutes=self._config.max_processing_minutes,
            retry_policy=self._retry_policy,
            sleeper=self._sleeper,
            state_repository=self._state_repository,
            continuation_prompt_factory=self._continuation_prompt_factory,
        )

    def generate(
        self,
        payload: OptimizationInput,
        *,
        tracer_factory: LLMTraceRecorderFactory | None = None,
    ) -> OptimizationOutput:
        factory = tracer_factory or self._tracer_factory
        invocation = self._metadata_builder.build(payload, factory)
        artifacts = self._scenario_preparer.prepare(payload, invocation)
        return self._scenario_executor.execute(payload, artifacts, invocation)


__all__ = [
    "LLMProviderConfig",
    "PromptedLLMProvider",
    "build_tail_continuation_prompt_factory",
]
