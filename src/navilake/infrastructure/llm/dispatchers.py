from __future__ import annotations

import logging
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence, cast

from ...application.dto import OptimizationInput
from .config import LLMProviderConfig
from .conversation import LLMMessage

if TYPE_CHECKING:  # pragma: no cover - imported for type checking only
    from openai.types.chat import ChatCompletionMessageParam

logger = logging.getLogger(__name__)

_INCOMPLETE_RESPONSE_PREVIEW_LIMIT = 2_000


def _preview_content(value: str, *, limit: int = _INCOMPLETE_RESPONSE_PREVIEW_LIMIT) -> str:
    if limit <= 0 or len(value) <= limit:
        return value
    return value[:limit] + f"...<truncated {len(value) - limit} chars>"


class LLMDispatchError(RuntimeError):
    """Raised when executing a prompt fails at the transport layer."""


@dataclass(slots=True)
class LLMDispatchResult:
    """Raw LLM response payload with auxiliary metadata."""

    content: str | Mapping[str, Any]
    finish_reason: str | None = None


@dataclass(slots=True, frozen=True)
class LLMDispatchOptions:
    """Per-call overrides and metadata for a dispatcher invocation."""

    profile: str | None = None
    parameters: Mapping[str, Any] | None = None


class LLMDispatcher(Protocol):
    def dispatch(
        self,
        messages: Sequence[LLMMessage],
        payload: OptimizationInput,
        *,
        options: LLMDispatchOptions | None = None,
    ) -> LLMDispatchResult: ...


class StubLLMDispatcher(LLMDispatcher):
    def __init__(self, *, new_schema: str) -> None:
        self._new_schema = new_schema

    def dispatch(
        self,
        messages: Sequence[LLMMessage],
        payload: OptimizationInput,
        *,
        options: LLMDispatchOptions | None = None,
    ) -> LLMDispatchResult:  # noqa: D401
        del messages
        del options
        catalog_schema = payload.catalog_schema
        catalog = catalog_schema.catalog
        queries: list[Mapping[str, Any]] = []
        for item in payload.queries:
            target_table = f"{catalog}.{self._new_schema}.{item.queryid.hex[:8]}_table"
            rewritten = f"SELECT * FROM {target_table}"
            queries.append({"queryid": str(item.queryid), "query": rewritten})
        return LLMDispatchResult(
            content={
                "ddl": [
                    {"statement": f"CREATE SCHEMA IF NOT EXISTS {catalog}.{self._new_schema}"},
                ],
                "migrations": [],
                "queries": queries,
            },
            finish_reason="stop",
        )


class OpenAILLMDispatcher(LLMDispatcher):
    def __init__(
        self,
        *,
        api_key: str,
        api_base: str | None,
        model: str,
        temperature: float,
        max_tokens: int,
        max_processing_minutes: float,
        profiles: Mapping[str, Mapping[str, object]] | None = None,
    ) -> None:
        if not api_key:
            msg = "OPENAI_API_KEY must be configured for openai provider"
            raise RuntimeError(msg)
        self._api_key = api_key
        self._api_base = api_base
        self._max_processing_minutes = max_processing_minutes
        self._incomplete_attempts: list[dict[str, Any]] = []
        self._profiles = {key: dict(value) for key, value in (profiles or {}).items()}
        self._base_request_kwargs: dict[str, Any] = {
            "model": model,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }

    def dispatch(
        self,
        messages: Sequence[LLMMessage],
        payload: OptimizationInput,
        *,
        options: LLMDispatchOptions | None = None,
    ) -> LLMDispatchResult:  # noqa: D401
        try:
            from openai import OpenAI
            from openai.types.shared import ResponseFormatJSONObject
        except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("openai package is not installed") from exc

        client = OpenAI(api_key=self._api_key, base_url=self._api_base)

        max_minutes = self._max_processing_minutes
        attempt_count = 0
        total_attempt_seconds = 0.0

        openai_messages: list[ChatCompletionMessageParam] = [
            cast("ChatCompletionMessageParam", {"role": msg.role, "content": msg.content})
            for msg in messages
        ]

        chat_completions = cast(
            Any, client.chat.completions
        )  # openai SDK exposes typed overloads incompatible with mypy stubs

        request_kwargs = self._prepare_request_kwargs(options)
        if request_kwargs.get("response_format") is None:
            request_kwargs["response_format"] = ResponseFormatJSONObject(type="json_object")
        request_kwargs["messages"] = openai_messages

        while True:
            attempt_count += 1
            attempt_started = monotonic()
            response = chat_completions.create(**request_kwargs)
            attempt_duration = monotonic() - attempt_started
            total_attempt_seconds += attempt_duration

            choice = response.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            content = choice.message.content or ""

            if finish_reason == "stop":
                if not content:
                    raise RuntimeError("OpenAI response contained no content")
                return LLMDispatchResult(content=content, finish_reason=finish_reason)

            log_extra = {
                "finish_reason": finish_reason,
                "attempt": attempt_count,
                "attempt_duration_seconds": attempt_duration,
            }
            if content:
                log_extra["content_preview"] = _preview_content(content)
                self._incomplete_attempts.append(
                    {
                        "attempt": attempt_count,
                        "finish_reason": finish_reason,
                        "duration_seconds": attempt_duration,
                        "content": content,
                    }
                )
            logger.warning(
                "OpenAI response finished without stop reason",
                extra=log_extra,
            )

            if max_minutes <= 0:
                raise RuntimeError(
                    f"OpenAI response interrupted before completion (finish_reason={finish_reason})"
                )

            total_minutes_used = total_attempt_seconds / 60
            remaining_minutes = max_minutes - total_minutes_used
            average_attempt_minutes = (total_attempt_seconds / attempt_count) / 60

            if remaining_minutes < average_attempt_minutes:
                raise RuntimeError("LLM processing time budget exhausted before completion")

            return LLMDispatchResult(
                content=content or "", finish_reason=finish_reason or "unknown"
            )

    def consume_incomplete_attempts(self) -> list[dict[str, Any]]:
        attempts = list(self._incomplete_attempts)
        self._incomplete_attempts.clear()
        return attempts

    def _prepare_request_kwargs(self, options: LLMDispatchOptions | None) -> dict[str, Any]:
        kwargs = dict(self._base_request_kwargs)
        profile = options.profile if options else None
        if profile:
            profile_kwargs = self._profiles.get(profile)
            if profile_kwargs is None:
                msg = f"Unknown LLM dispatch profile: {profile}"
                raise RuntimeError(msg)
            kwargs.update(profile_kwargs)
        extra = options.parameters if options and options.parameters else None
        if extra:
            kwargs.update(dict(extra))
        return kwargs


class LLMDispatcherFactory(Protocol):
    def create(self, config: LLMProviderConfig) -> LLMDispatcher: ...


class DefaultLLMDispatcherFactory(LLMDispatcherFactory):
    def create(self, config: LLMProviderConfig) -> LLMDispatcher:  # noqa: D401
        provider_id = (config.provider or "stub").strip().lower()
        if provider_id == "stub":
            return StubLLMDispatcher(new_schema=config.new_schema)
        if provider_id == "openai":
            return OpenAILLMDispatcher(
                api_key=config.openai_api_key or "",
                api_base=config.openai_api_base,
                model=config.response_model,
                temperature=config.response_temperature,
                max_tokens=config.response_max_tokens,
                max_processing_minutes=config.max_processing_minutes,
                profiles=config.dispatch_profiles,
            )
        msg = f"Unsupported LLM provider: {config.provider}"
        raise RuntimeError(msg)


__all__ = [
    "DefaultLLMDispatcherFactory",
    "LLMDispatchError",
    "LLMDispatchOptions",
    "LLMDispatchResult",
    "LLMDispatcher",
    "LLMDispatcherFactory",
    "OpenAILLMDispatcher",
    "StubLLMDispatcher",
]
