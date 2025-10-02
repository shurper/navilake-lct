from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(slots=True)
class LLMProviderConfig:
    provider: str
    prompt_template_path: str | None
    followup_prompt_template_path: str | None
    prompt_version: str
    max_input_tokens: int
    response_model: str
    new_schema: str
    catalog: str
    target_schema: str
    response_temperature: float = 0.0
    response_max_tokens: int = 32_000
    max_processing_minutes: float = 5.0
    openai_api_key: str | None = None
    openai_api_base: str | None = None
    dispatch_profiles: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    scenario_step_settings: Mapping[str, Mapping[str, object]] = field(default_factory=dict)


__all__ = ["LLMProviderConfig"]
