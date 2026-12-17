"""Lazy-loaded local Transformers streaming inference engine."""

from __future__ import annotations

import re
from collections.abc import Iterator
from threading import Lock, Thread
from typing import Any

from simple_chatbot.memory import SimpleMemory
from simple_chatbot.prompting import (
    DEFAULT_STOP_MARKERS,
    build_prompt,
    clean_response,
    contains_stop_marker,
)

DEFAULT_MODEL_ID = "microsoft/phi-2"


def _supports_dtype_kwarg(transformers_version: str) -> bool:
    """Return True when ``transformers`` accepts ``dtype=`` (>= 4.56) instead of ``torch_dtype=``."""
    match = re.match(r"^(\d+)\.(\d+)", transformers_version)
    if match is None:
        return False
    return (int(match.group(1)), int(match.group(2))) >= (4, 56)


class ChatEngine:
    """Manages lazy model/tokenizer loading and streaming generation."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        self.model_id = model_id
        self.model: Any = None
        self.tokenizer: Any = None
        self.device: str = "cpu"
        self._load_lock = Lock()

    def load(self) -> None:
        """Load the tokenizer and causal LM once on demand."""
        if self.model is not None and self.tokenizer is not None:
            return

        with self._load_lock:
            if self.model is not None and self.tokenizer is not None:
                return

            try:
                import torch
                import transformers
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    'Inference dependencies are missing. Install them with: pip install -e ".[app]"'
                ) from exc

            use_cuda = torch.cuda.is_available()
            self.device = "cuda" if use_cuda else "cpu"
            use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
            model_dtype = (
                torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)
            )
            dtype_kwarg = (
                {"dtype": model_dtype}
                if _supports_dtype_kwarg(getattr(transformers, "__version__", "0.0"))
                else {"torch_dtype": model_dtype}
            )

            print(f"Loading model '{self.model_id}' on {self.device.upper()} ({model_dtype})...")
            tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                **dtype_kwarg,
                device_map="auto" if use_cuda else None,
                low_cpu_mem_usage=True,
            )
            if not use_cuda:
                model = model.to("cpu")
            model.eval()

            self.tokenizer = tokenizer
            self.model = model
            print("Model loaded successfully.")

    def stream_reply(
        self,
        message: str,
        system_prompt: str,
        memory: SimpleMemory,
        *,
        max_tokens: int = 300,
        temperature: float = 0.7,
    ) -> Iterator[str]:
        """Yield partial assistant text chunks and commit the cleaned turn to ``memory``."""
        max_new_tokens = int(max_tokens)
        if max_new_tokens <= 0:
            raise ValueError(f"max_tokens must be > 0, got {max_tokens}.")

        self.load()
        from transformers import TextIteratorStreamer

        prompt = build_prompt(message, system_prompt, history=memory)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        temp_val = float(temperature)
        do_sample = temp_val > 0.0
        generation_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "stop_strings": list(DEFAULT_STOP_MARKERS),
            "tokenizer": self.tokenizer,
            "streamer": streamer,
        }
        if do_sample:
            generation_kwargs["temperature"] = temp_val
            generation_kwargs["top_p"] = 0.9

        generation_error: list[BaseException] = []

        def _run_generate() -> None:
            try:
                self.model.generate(**generation_kwargs)
            except BaseException as exc:  # noqa: BLE001
                generation_error.append(exc)
            finally:
                # Always terminate the streamer queue so the consumer loop cannot hang on error.
                streamer.end()

        thread = Thread(target=_run_generate, daemon=True)
        thread.start()

        response = ""
        try:
            for token in streamer:
                response += token
                if contains_stop_marker(response):
                    break
                yield response
        finally:
            thread.join()

        if generation_error:
            raise generation_error[0]

        cleaned = clean_response(response)
        memory.save_context({"input": message}, {"output": cleaned})
        yield cleaned
