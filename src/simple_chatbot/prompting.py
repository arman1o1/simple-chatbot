"""Prompt formatting and stop-marker cleanup utilities for Phi-2 conversations."""

from __future__ import annotations

from collections.abc import Sequence

from simple_chatbot.memory import Message, SimpleMemory

DEFAULT_STOP_MARKERS: tuple[str, ...] = ("User:", "Instruct:", "\n\n\n")


def build_prompt(
    message: str,
    system_prompt: str,
    history: Sequence[Message] | SimpleMemory | None = None,
) -> str:
    """Build a Phi-2 instruction prompt from system prompt, rolling history, and user message."""
    if isinstance(history, SimpleMemory):
        messages = history.load_memory_variables().get("history", [])
    elif history is not None:
        messages = list(history)
    else:
        messages = []

    lines = [f"Instruct: {system_prompt.strip()}"]
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            lines.append(f"User: {content}")
        elif role == "assistant":
            lines.append(f"Assistant: {content}")

    lines.append(f"User: {message}")
    lines.append("Assistant:")
    return "\n".join(lines)


def clean_response(
    response: str,
    stop_markers: Sequence[str] = DEFAULT_STOP_MARKERS,
) -> str:
    """Truncate a generated response at the earliest stop marker and strip whitespace."""
    earliest_idx = len(response)
    for marker in stop_markers:
        if not marker:
            continue
        idx = response.find(marker)
        if idx != -1 and idx < earliest_idx:
            earliest_idx = idx
    return response[:earliest_idx].strip()


def contains_stop_marker(
    text: str,
    stop_markers: Sequence[str] = DEFAULT_STOP_MARKERS,
) -> bool:
    """Return True if ``text`` contains any configured stop marker."""
    return any(marker in text for marker in stop_markers if marker)
