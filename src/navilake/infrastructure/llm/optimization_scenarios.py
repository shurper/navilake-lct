from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from typing import Any, Mapping, Sequence

from ...application.dto import OptimizationOutput
from .dispatchers import LLMDispatchOptions
from .prompting import PromptBuilder, PromptContext, load_template_text
from .responses import LLMResponseParser
from .scenarios import (
    DispatchOptionsFactory,
    MessageRole,
    Scenario,
    ScenarioContext,
    ScenarioStep,
)
from .signals import ResponseSignalRenderer, ResponseSignalType

_TEMPLATES_PACKAGE = "navilake.infrastructure.llm.templates"
_DEFAULT_FOLLOWUP_TEMPLATE = "default_prompt_b.txt"


def _build_followup_builder(context: PromptContext, template_path: str | None) -> PromptBuilder:
    if template_path:
        template_text = load_template_text(template_path)
    else:
        template_text = (
            resources.files(_TEMPLATES_PACKAGE)
            .joinpath(_DEFAULT_FOLLOWUP_TEMPLATE)
            .read_text(encoding="utf-8")
        )
    return PromptBuilder(template_text=template_text, context=context)


def _store_output(context: ScenarioContext, output: OptimizationOutput, *, key: str) -> None:
    existing = context.retrieve("outputs")
    outputs: list[OptimizationOutput]
    if isinstance(existing, list):
        outputs = list(existing)
    else:
        outputs = []
    outputs.append(output)
    context.store("outputs", outputs)
    context.store(key, output)
    context.store("current_output", output)


@dataclass(slots=True)
class ScenarioStepSettings:
    profile: str | None = None
    message_role: MessageRole | None = None
    reset_conversation: bool | None = None
    prompt_template_path: str | None = None
    extra_variables: Mapping[str, Any] | None = None


@dataclass(slots=True)
class DefaultOptimizationScenario(Scenario):
    """Two-step scenario: primary optimization followed by follow-up validation."""

    parser: LLMResponseParser
    prompt_context: PromptContext
    first_builder: PromptBuilder
    followup_builder: PromptBuilder
    followup_extra_variables: Mapping[str, Any] | None = None
    signal_renderer: ResponseSignalRenderer = field(default_factory=ResponseSignalRenderer)
    step_settings: Mapping[str, ScenarioStepSettings] = field(default_factory=dict)

    def steps(self, context: ScenarioContext) -> Sequence[ScenarioStep]:
        def _settings(step_name: str) -> ScenarioStepSettings | None:
            return self.step_settings.get(step_name)

        def _dispatch_options_factory(step_name: str) -> DispatchOptionsFactory | None:
            settings = _settings(step_name)
            profile = settings.profile if settings else None
            if not profile:
                return None

            def _factory(_: ScenarioContext) -> LLMDispatchOptions:
                return LLMDispatchOptions(profile=profile)

            return _factory

        def _message_role(step_name: str) -> MessageRole:
            settings = _settings(step_name)
            role = settings.message_role if settings and settings.message_role else None
            return role or "user"

        def _reset_conversation(step_name: str) -> bool:
            settings = _settings(step_name)
            return (
                bool(settings.reset_conversation)
                if settings and settings.reset_conversation
                else False
            )

        def _builder_for(step_name: str, default_builder: PromptBuilder) -> PromptBuilder:
            settings = _settings(step_name)
            if settings and settings.prompt_template_path:
                return PromptBuilder.from_settings(
                    template_path=settings.prompt_template_path,
                    context=self.prompt_context,
                )
            return default_builder

        def _first_prompt(ctx: ScenarioContext) -> str:
            builder = _builder_for("initial", self.first_builder)
            settings = _settings("initial")
            extra = settings.extra_variables if settings and settings.extra_variables else None
            return builder.build(ctx.payload, extra_variables=extra)

        def _first_response(ctx: ScenarioContext, raw: Any) -> None:
            output = self.parser.parse(raw)
            _store_output(ctx, output, key="initial_output")

        def _followup_prompt(ctx: ScenarioContext) -> str:
            extra = dict(self.followup_extra_variables or {})
            extra.setdefault("PREVIOUS_RESPONSE", ctx.last_serialized_response or "")
            extra.setdefault(
                "SIGNAL_REUSE_PREVIOUS_PAYLOAD",
                self.signal_renderer.render(ResponseSignalType.REUSE_PREVIOUS_PAYLOAD),
            )
            extra.setdefault(
                "SIGNAL_NEEDS_HUMAN_REVIEW",
                self.signal_renderer.render(ResponseSignalType.NEEDS_HUMAN_REVIEW),
            )
            settings = _settings("followup")
            if settings and settings.extra_variables:
                extra.update(settings.extra_variables)
            builder = _builder_for("followup", self.followup_builder)
            return builder.build(ctx.payload, extra_variables=extra)

        def _followup_response(ctx: ScenarioContext, raw: Any) -> None:
            output = self.parser.parse(raw)
            _store_output(ctx, output, key="followup_output")

        return [
            ScenarioStep(
                name="initial",
                prompt_factory=_first_prompt,
                response_handler=_first_response,
                message_role=_message_role("initial"),
                reset_conversation=_reset_conversation("initial"),
                dispatch_options_factory=_dispatch_options_factory("initial"),
            ),
            ScenarioStep(
                name="followup",
                prompt_factory=_followup_prompt,
                response_handler=_followup_response,
                message_role=_message_role("followup"),
                reset_conversation=_reset_conversation("followup"),
                dispatch_options_factory=_dispatch_options_factory("followup"),
            ),
        ]


def build_default_optimization_scenario(
    *,
    parser: LLMResponseParser,
    prompt_context: PromptContext,
    primary_template_path: str | None,
    followup_template_path: str | None,
    followup_extra_variables: Mapping[str, Any] | None = None,
    signal_renderer: ResponseSignalRenderer | None = None,
    scenario_step_settings: Mapping[str, Mapping[str, Any]] | None = None,
) -> DefaultOptimizationScenario:
    first_builder = PromptBuilder.from_settings(
        template_path=primary_template_path, context=prompt_context
    )
    followup_builder = _build_followup_builder(prompt_context, followup_template_path)
    return DefaultOptimizationScenario(
        parser=parser,
        prompt_context=prompt_context,
        first_builder=first_builder,
        followup_builder=followup_builder,
        followup_extra_variables=followup_extra_variables,
        signal_renderer=signal_renderer or ResponseSignalRenderer(),
        step_settings=_normalize_step_settings(scenario_step_settings or {}),
    )


def _normalize_step_settings(
    raw_settings: Mapping[str, Mapping[str, Any]]
) -> dict[str, ScenarioStepSettings]:
    normalized: dict[str, ScenarioStepSettings] = {}
    for name, value in raw_settings.items():
        data = dict(value)
        profile = data.get("profile") if isinstance(data.get("profile"), str) else None
        message_role = (
            data.get("message_role") if isinstance(data.get("message_role"), str) else None
        )
        reset = (
            data.get("reset_conversation")
            if isinstance(data.get("reset_conversation"), bool)
            else None
        )
        prompt_template_path = (
            data.get("prompt_template_path")
            if isinstance(data.get("prompt_template_path"), str)
            else None
        )
        extra = (
            data.get("extra_variables")
            if isinstance(data.get("extra_variables"), Mapping)
            else None
        )
        normalized[name] = ScenarioStepSettings(
            profile=profile,
            message_role=message_role,
            reset_conversation=reset,
            prompt_template_path=prompt_template_path,
            extra_variables=dict(extra) if extra else None,
        )
    return normalized


__all__ = [
    "DefaultOptimizationScenario",
    "ScenarioStepSettings",
    "build_default_optimization_scenario",
]
