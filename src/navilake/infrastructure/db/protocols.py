from types import TracebackType
from typing import Any, Protocol, Sequence, TypeVar

T_co = TypeVar("T_co", covariant=True)


class CursorProto(Protocol):
    def execute(self, operation: str, parameters: Sequence[Any] | None = None) -> None: ...
    def fetchall(self) -> list[tuple[Any, ...]]: ...


class ConnectionProto(Protocol):
    def cursor(self) -> CursorProto: ...
    def close(self) -> None: ...

    # добавить методы контекстного менеджера
    def __enter__(self: T_co) -> T_co: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...
