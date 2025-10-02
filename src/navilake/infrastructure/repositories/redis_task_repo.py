from __future__ import annotations

import gzip
import json
import logging
from typing import Any, Mapping, cast
from uuid import UUID

from redis import Redis

from ...domain.entities import OptimizationTask
from ...domain.repositories import TaskRepository
from ...domain.value_objects import TaskPayload

logger = logging.getLogger(__name__)


class RedisTaskRepository(TaskRepository):
    def __init__(
        self,
        client: Redis,
        *,
        namespace: str = "navilake:tasks",
        ttl_seconds: int | None = None,
        compression_enabled: bool = True,
    ) -> None:
        self._client = client
        self._namespace = namespace.rstrip(":")
        self._ttl_seconds = ttl_seconds
        self._compression_enabled = compression_enabled

    def save(self, task: OptimizationTask) -> None:
        payload: dict[str, Any] = {
            "id": str(task.id),
            "payload": task.payload.to_dict(),
        }
        key = self._build_key(task.id)
        serialized = self._encode(payload)
        try:
            self._client.set(key, serialized, ex=self._ttl_seconds)
        except Exception as exc:  # noqa: BLE001 - infrastructure boundary
            logger.error("Failed to persist task", extra={"task_id": str(task.id)}, exc_info=exc)
            raise

    def get(self, task_id: UUID) -> OptimizationTask | None:
        key = self._build_key(task_id)
        try:
            raw = self._client.get(key)
        except Exception as exc:  # noqa: BLE001 - infrastructure boundary
            logger.error("Failed to load task", extra={"task_id": str(task_id)}, exc_info=exc)
            raise
        if raw is None:
            return None
        try:
            data = self._decode(raw)
        except json.JSONDecodeError as exc:  # pragma: no cover - defensive
            logger.error(
                "Stored task payload is not valid JSON",
                extra={"task_id": str(task_id)},
                exc_info=exc,
            )
            raise RuntimeError("Corrupted task payload in Redis") from exc
        task_uuid = UUID(str(data["id"]))
        payload_data = cast(Mapping[str, Any], data["payload"])
        task_payload = TaskPayload.from_dict(payload_data)
        return OptimizationTask(id=task_uuid, payload=task_payload)

    def delete(self, task_id: UUID) -> None:
        key = self._build_key(task_id)
        try:
            self._client.delete(key)
        except Exception as exc:  # noqa: BLE001 - infrastructure boundary
            logger.error("Failed to delete task", extra={"task_id": str(task_id)}, exc_info=exc)
            raise

    def _build_key(self, task_id: UUID) -> str:
        return f"{self._namespace}:{task_id}" if self._namespace else str(task_id)

    def _encode(self, payload: Mapping[str, Any]) -> bytes:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        raw = data.encode("utf-8")
        if not self._compression_enabled:
            return raw
        return gzip.compress(raw)

    def _decode(self, raw: bytes | str) -> dict[str, Any]:
        if isinstance(raw, str):
            raw_bytes = raw.encode("utf-8")
        else:
            raw_bytes = raw
        if not raw_bytes:
            raise json.JSONDecodeError("Empty payload", "", 0)
        if raw_bytes.startswith(b"\x1f\x8b"):
            try:
                raw_bytes = gzip.decompress(raw_bytes)
            except OSError as exc:  # pragma: no cover - defensive
                raise json.JSONDecodeError("Corrupted compressed payload", "", 0) from exc
        text = raw_bytes.decode("utf-8")
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise json.JSONDecodeError("Payload must be a JSON object", text, 0)
        if "id" not in parsed or "payload" not in parsed:
            raise json.JSONDecodeError("Payload missing required keys", text, 0)
        payload_data = parsed["payload"]
        if not isinstance(payload_data, Mapping):
            raise json.JSONDecodeError("Payload field must be a mapping", text, 0)
        return cast(dict[str, Any], parsed)
