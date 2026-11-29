"""Small application contract, independent of models and the agent loop."""
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class Operation:
    name: str
    description: str
    parameters: dict[str, Any]
    changes_state: bool = False


@dataclass(frozen=True)
class ApplicationResult:
    success: bool
    result: Any = None
    error: str | None = None

    @classmethod
    def failure(cls, code: str):
        # Codes, never raw HTTP responses/exceptions (which can contain secrets).
        return cls(False, error=code)


class ApplicationAdapter(Protocol):
    """Adapters must bound I/O by timeout and never retry a state-changing call.

    Adapters are shared by chats: keep no conversation state, receive chat_id
    explicitly, and never read credentials from model arguments.
    """
    id: str

    def operations(self) -> tuple[Operation, ...]: ...
    def check_connection(self) -> ApplicationResult: ...
    def execute(self, operation: str, arguments: dict, *, chat_id: str | None) -> ApplicationResult: ...
    def close(self) -> None: ...
