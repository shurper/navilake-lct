from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "dev"

    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str | None = None
    celery_result_backend: str | None = None
    celery_task_always_eager: bool = False
    celery_task_eager_propagates: bool = True
    celery_task_store_eager_result: bool = False

    trino_host: str = "localhost"
    trino_port: int = 8080
    trino_user: str = "navilake"
    trino_catalog: str = "hive"
    trino_schema: str = "default"

    redis_task_namespace: str = "navilake:tasks"
    redis_task_ttl_seconds: int | None = None
    redis_task_compression_enabled: bool = True

    llm_provider: str = "stub"
    llm_prompt_template_path: str | None = None
    llm_followup_prompt_template_path: str | None = None
    llm_prompt_version: str = "v1"
    llm_max_input_tokens: int = 80000
    llm_response_model: str = "openai/gpt-4o-mini"
    llm_response_temperature: float = 0.0
    llm_response_max_tokens: int = 32000
    llm_new_schema: str = "optimized"
    llm_trace_enabled: bool = True
    llm_trace_dir: str | None = "var/llm-traces"
    llm_trace_max_chars: int = 100000
    llm_max_processing_minutes: float = 5.0
    llm_continuation_tail_length: int = 20
    openai_api_key: str | None = None
    openai_api_base: str | None = None
    llm_dispatch_profiles: str | None = None
    llm_scenario_step_profiles: str | None = None

    @field_validator("app_env")
    @classmethod
    def _normalize_env(cls, value: str) -> str:
        return value.lower()

    @field_validator("celery_task_always_eager", mode="before")
    @classmethod
    def _normalize_bool(cls, value: bool | str) -> bool:
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @field_validator("celery_task_eager_propagates", mode="before")
    @classmethod
    def _normalize_propagates(cls, value: bool | str) -> bool:
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @field_validator("celery_task_store_eager_result", mode="before")
    @classmethod
    def _normalize_store_result(cls, value: bool | str) -> bool:
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @field_validator("redis_task_compression_enabled", mode="before")
    @classmethod
    def _normalize_compression(cls, value: bool | str | None) -> bool:
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "on"}
        if value is None:
            return True
        return bool(value)

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False
    )

    @property
    def broker_url(self) -> str:
        return self.celery_broker_url or self.redis_url

    @property
    def result_backend(self) -> str:
        return self.celery_result_backend or self.redis_url

    @property
    def is_test_env(self) -> bool:
        return self.app_env == "test"

    def celery_options(self) -> dict[str, object]:
        if self.is_test_env:
            # Tests should never rely on external brokers/backends; force in-memory setup.
            return {
                "broker_url": "memory://",
                "result_backend": "cache+memory://",
                "task_always_eager": True,
                "task_eager_propagates": True,
                "task_store_eager_result": True,
            }
        return {
            "broker_url": self.broker_url,
            "result_backend": self.result_backend,
            "task_always_eager": self.celery_task_always_eager,
            "task_eager_propagates": self.celery_task_eager_propagates,
            "task_store_eager_result": self.celery_task_store_eager_result,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
