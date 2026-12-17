"""Rolling-window conversation memory buffer without external dependencies."""

from __future__ import annotations

from typing import Any

Message = dict[str, str]


class SimpleMemory:
    """Stores the most recent ``k`` user/assistant turns in memory."""

    def __init__(self, k: int = 10) -> None:
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}.")
        self.k = k
        self.messages: list[Message] = []

    def save_context(self, inputs: dict[str, str], outputs: dict[str, str]) -> None:
        """Append a user/assistant turn and trim to the last ``k`` turns."""
        self.messages.append({"role": "user", "content": inputs["input"]})
        self.messages.append({"role": "assistant", "content": outputs["output"]})
        self._trim()

    def load_memory_variables(
        self, inputs: dict[str, Any] | None = None
    ) -> dict[str, list[Message]]:
        """Return a defensive copy of stored conversation messages."""
        del inputs
        return {"history": [dict(msg) for msg in self.messages]}

    def clear(self) -> None:
        """Clear all stored conversation turns."""
        self.messages.clear()

    def __len__(self) -> int:
        return len(self.messages)

    def _trim(self) -> None:
        if self.k == 0:
            self.messages.clear()
            return
        max_messages = self.k * 2
        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]
