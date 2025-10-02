from __future__ import annotations

import gzip
import json
from typing import Any, cast
from uuid import UUID, uuid4

from navilake.domain.entities import OptimizationTask
from navilake.domain.value_objects import DDLStatement, QueryWorkloadItem, TaskPayload
from navilake.infrastructure.repositories.redis_task_repo import RedisTaskRepository


class _FakeRedisClient:
    def __init__(self) -> None:
        self.storage: dict[str, tuple[Any, int | None]] = {}

    def set(self, key: str, value: bytes | str, ex: int | None = None) -> None:
        self.storage[key] = (value, ex)

    def get(self, key: str) -> bytes | str | None:
        entry = self.storage.get(key)
        if entry is None:
            return None
        return cast(bytes | str, entry[0])

    def delete(self, key: str) -> None:
        self.storage.pop(key, None)


def _sample_task() -> OptimizationTask:
    payload = TaskPayload(
        url="jdbc://example",
        ddl=(DDLStatement("CREATE TABLE lake.analytics.t (id INT)"),),
        queries=(
            QueryWorkloadItem(
                query_id=UUID("00000000-0000-0000-0000-000000000001"),
                query="SELECT * FROM lake.analytics.t",
                run_quantity=1,
            ),
        ),
    )
    return OptimizationTask(id=uuid4(), payload=payload)


def test_repository_stores_compressed_payload_by_default() -> None:
    client = _FakeRedisClient()
    repo = RedisTaskRepository(cast(Any, client), namespace="test")
    task = _sample_task()

    repo.save(task)

    stored_value = client.storage["test:" + str(task.id)][0]
    assert isinstance(stored_value, bytes)
    assert stored_value.startswith(b"\x1f\x8b"), "Expected gzip header in stored payload"
    restored = gzip.decompress(stored_value)
    payload = json.loads(restored.decode("utf-8"))
    assert payload["id"] == str(task.id)


def test_repository_reads_legacy_plain_payload() -> None:
    client = _FakeRedisClient()
    repo = RedisTaskRepository(cast(Any, client), namespace="legacy")
    task = _sample_task()
    raw_key = "legacy:" + str(task.id)
    plain_payload = json.dumps(
        {"id": str(task.id), "payload": task.payload.to_dict()}, ensure_ascii=False
    )
    client.set(raw_key, plain_payload)

    restored = repo.get(task.id)

    assert restored == task


def test_repository_can_disable_compression() -> None:
    client = _FakeRedisClient()
    repo = RedisTaskRepository(cast(Any, client), namespace="plain", compression_enabled=False)
    task = _sample_task()

    repo.save(task)

    stored_value = client.storage["plain:" + str(task.id)][0]
    assert isinstance(stored_value, bytes)
    assert not stored_value.startswith(b"\x1f\x8b")

    restored = repo.get(task.id)
    assert restored == task
