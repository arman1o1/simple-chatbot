"""Lightweight local streaming AI chatbot package."""

from __future__ import annotations

from simple_chatbot.memory import Message, SimpleMemory
from simple_chatbot.prompting import DEFAULT_STOP_MARKERS, build_prompt, clean_response

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_STOP_MARKERS",
    "Message",
    "SimpleMemory",
    "__version__",
    "build_prompt",
    "clean_response",
]
