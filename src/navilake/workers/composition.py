from __future__ import annotations

import json
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from celery import Celery

from ..application.use_cases.generate_optimization import GenerateOptimizationUseCase
from ..core.config import Settings, get_settings
from ..infrastructure.llm.config import LLMProviderConfig
from ..infrastructure.llm.recommender import (
    PromptedLLMProvider,
    build_tail_continuation_prompt_factory,
)
from ..infrastructure.llm.tracing import build_factory_from_settings
from ..infrastructure.queue.celery_app import celery_app, configure_celery_app


@dataclass(frozen=True, slots=True)
class WorkerContainer:
    celery_app: Celery
    generate_optimization: GenerateOptimizationUseCase


ContainerFactory = Callable[[], WorkerContainer]

_container: WorkerContainer | None = None
_container_factory: ContainerFactory | None = None

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def configure_worker_celery_app(settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    configure_celery_app(celery_app, options=cfg.celery_options())


def build_worker_container(settings: Settings | None = None) -> WorkerContainer:
    cfg = settings or get_settings()
    configure_worker_celery_app(cfg)

    tracer_factory = build_factory_from_settings(cfg)
    dispatch_profiles = _normalize_dispatch_profiles(
        _load_json_mapping_from_file(
            cfg.llm_dispatch_profiles, setting_name="llm_dispatch_profiles"
        ),
        setting_name="llm_dispatch_profiles",
    )
    scenario_step_settings = _normalize_step_settings(
        _load_json_mapping_from_file(
            cfg.llm_scenario_step_profiles, setting_name="llm_scenario_step_profiles"
        ),
        setting_name="llm_scenario_step_profiles",
    )
    llm_config = LLMProviderConfig(
        provider=cfg.llm_provider,
        prompt_template_path=cfg.llm_prompt_template_path,
        followup_prompt_template_path=cfg.llm_followup_prompt_template_path,
        prompt_version=cfg.llm_prompt_version,
        max_input_tokens=cfg.llm_max_input_tokens,
        response_model=cfg.llm_response_model,
        response_temperature=cfg.llm_response_temperature,
        response_max_tokens=cfg.llm_response_max_tokens,
        new_schema=cfg.llm_new_schema,
        catalog=cfg.trino_catalog,
        target_schema=cfg.trino_schema,
        max_processing_minutes=cfg.llm_max_processing_minutes,
        openai_api_key=cfg.openai_api_key,
        openai_api_base=cfg.openai_api_base,
        dispatch_profiles=dispatch_profiles,
        scenario_step_settings=scenario_step_settings,
    )

    continuation_prompt_factory = build_tail_continuation_prompt_factory(
        tail_length=cfg.llm_continuation_tail_length
    )
    llm_provider = PromptedLLMProvider(
        config=llm_config,
        tracer_factory=tracer_factory,
        continuation_prompt_factory=continuation_prompt_factory,
    )
    generate_uc = GenerateOptimizationUseCase(llm_provider)
    return WorkerContainer(celery_app=celery_app, generate_optimization=generate_uc)


def get_worker_container() -> WorkerContainer:
    global _container
    if _container is None:
        factory = _container_factory or build_worker_container
        _container = factory()
    return _container


def set_worker_container_factory(factory: ContainerFactory) -> None:
    global _container_factory, _container
    _container_factory = factory
    _container = None


def set_worker_container(container: WorkerContainer) -> None:
    global _container
    _container = container


def reset_worker_container() -> None:
    global _container, _container_factory
    _container = None
    _container_factory = None


__all__ = [
    "configure_worker_celery_app",
    "WorkerContainer",
    "build_worker_container",
    "get_worker_container",
    "reset_worker_container",
    "set_worker_container",
    "set_worker_container_factory",
]


def _load_json_mapping_from_file(value: str | None, *, setting_name: str) -> dict[str, Any]:
    if not value:
        return {}
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (_PROJECT_ROOT / path).resolve()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:  # pragma: no cover - configuration error
        msg = f"{setting_name} file not found: {path}"
        raise RuntimeError(msg) from exc
    except OSError as exc:  # pragma: no cover - configuration error
        msg = f"Failed to read {setting_name} file: {path}"
        raise RuntimeError(msg) from exc
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:  # pragma: no cover - configuration error
        msg = f"{setting_name} must contain valid JSON object: {exc.msg}"
        raise RuntimeError(msg) from exc
    if not isinstance(parsed, MappingABC):
        msg = f"{setting_name} JSON root must be an object"
        raise RuntimeError(msg)
    return dict(parsed)


def _normalize_dispatch_profiles(
    raw_profiles: Mapping[str, Any], *, setting_name: str
) -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    for key, value in raw_profiles.items():
        if not isinstance(key, str):
            msg = f"{setting_name} keys must be strings"
            raise RuntimeError(msg)
        if not isinstance(value, MappingABC):
            msg = f"{setting_name} values must be JSON objects"
            raise RuntimeError(msg)
        profiles[key] = dict(value)
    return profiles


_ALLOWED_MESSAGE_ROLES = {"system", "user", "assistant"}


def _normalize_step_settings(
    raw_mapping: Mapping[str, Any], *, setting_name: str
) -> dict[str, dict[str, Any]]:
    settings: dict[str, dict[str, Any]] = {}
    allowed_keys = {
        "profile",
        "message_role",
        "reset_conversation",
        "prompt_template_path",
        "extra_variables",
    }
    for key, value in raw_mapping.items():
        if not isinstance(key, str):
            msg = f"{setting_name} keys must be strings"
            raise RuntimeError(msg)
        if isinstance(value, str):
            normalized: dict[str, Any] = {"profile": value}
        elif isinstance(value, MappingABC):
            normalized = dict(value)
        else:
            msg = (
                f"{setting_name} values must be strings or JSON objects; "
                f"got type {type(value).__name__} for key '{key}'"
            )
            raise RuntimeError(msg)

        unknown = set(normalized) - allowed_keys
        if unknown:
            msg = f"{setting_name} entry '{key}' contains unsupported keys: {sorted(unknown)}"
            raise RuntimeError(msg)

        profile = normalized.get("profile")
        if profile is not None and not isinstance(profile, str):
            msg = f"{setting_name} entry '{key}' field 'profile' must be a string"
            raise RuntimeError(msg)

        message_role = normalized.get("message_role")
        if message_role is not None:
            if not isinstance(message_role, str):
                msg = f"{setting_name} entry '{key}' field 'message_role' must be a string"
                raise RuntimeError(msg)
            role = message_role.strip().lower()
            if role not in _ALLOWED_MESSAGE_ROLES:
                msg = (
                    f"{setting_name} entry '{key}' field 'message_role' must be one of "
                    f"{sorted(_ALLOWED_MESSAGE_ROLES)}"
                )
                raise RuntimeError(msg)
            normalized["message_role"] = role

        if "reset_conversation" in normalized:
            reset_value = normalized["reset_conversation"]
            if not isinstance(reset_value, bool):
                msg = f"{setting_name} entry '{key}' field 'reset_conversation' must be a boolean"
                raise RuntimeError(msg)

        if "prompt_template_path" in normalized and normalized["prompt_template_path"] is not None:
            if not isinstance(normalized["prompt_template_path"], str):
                msg = f"{setting_name} entry '{key}' field 'prompt_template_path' must be a string"
                raise RuntimeError(msg)

        if "extra_variables" in normalized:
            extra = normalized["extra_variables"]
            if extra is None:
                normalized["extra_variables"] = {}
            elif isinstance(extra, MappingABC):
                normalized["extra_variables"] = dict(extra)
            else:
                msg = f"{setting_name} entry '{key}' field 'extra_variables' must be a JSON object"
                raise RuntimeError(msg)

        settings[key] = normalized
    return settings
