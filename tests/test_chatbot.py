"""Unit and CLI smoke tests for simple-chatbot."""

from __future__ import annotations

import sys
import types
from threading import Event
from typing import Any

import pytest

from simple_chatbot.engine import ChatEngine
from simple_chatbot.memory import SimpleMemory
from simple_chatbot.prompting import build_prompt, clean_response, contains_stop_marker
from simple_chatbot.ui import _extract_message_text, append_user_message, build_demo, parse_args


def test_simple_memory_rolling_window_and_defensive_copy() -> None:
    mem = SimpleMemory(k=2)
    mem.save_context({"input": "q1"}, {"output": "a1"})
    mem.save_context({"input": "q2"}, {"output": "a2"})
    mem.save_context({"input": "q3"}, {"output": "a3"})

    history = mem.load_memory_variables()["history"]
    assert len(history) == 4
    assert [m["content"] for m in history] == ["q2", "a2", "q3", "a3"]

    # Mutating returned copy must not mutate internal memory
    history[0]["content"] = "mutated"
    assert mem.load_memory_variables()["history"][0]["content"] == "q2"

    mem.clear()
    assert len(mem) == 0


def test_simple_memory_k_zero_clears_instead_of_keeping_all() -> None:
    mem = SimpleMemory(k=0)
    mem.save_context({"input": "hi"}, {"output": "hello"})
    assert len(mem) == 0
    assert mem.load_memory_variables()["history"] == []

    with pytest.raises(ValueError, match="k must be >= 0"):
        SimpleMemory(k=-1)


def test_build_prompt_formats_system_history_and_user_turn() -> None:
    mem = SimpleMemory(k=5)
    mem.save_context({"input": "Hi"}, {"output": "Hello!"})

    prompt = build_prompt("How are you?", "Be concise.", history=mem)
    expected = "Instruct: Be concise.\nUser: Hi\nAssistant: Hello!\nUser: How are you?\nAssistant:"
    assert prompt == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello there! User: next question", "Hello there!"),
        ("Answer here.\n\n\nExtra hallucinated text", "Answer here."),
        ("Step 1 Instruct: do something else", "Step 1"),
        ("A Instruct: B User: C", "A"),
        ("  Clean answer without markers.  ", "Clean answer without markers."),
    ],
)
def test_clean_response_truncates_earliest_stop_marker(raw: str, expected: str) -> None:
    assert clean_response(raw) == expected


def test_contains_stop_marker() -> None:
    assert contains_stop_marker("Done. User:") is True
    assert contains_stop_marker("Done.\n\n\n") is True
    assert contains_stop_marker("Normal streaming text") is False


def test_append_user_message_ignores_blank_input() -> None:
    existing = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    cleared, updated, status = append_user_message("   ", existing)
    assert cleared == ""
    assert updated == existing
    assert updated is not existing
    assert status == ""

    cleared, updated, _ = append_user_message("  next question ", existing)
    assert cleared == ""
    assert len(updated) == 3
    assert updated[-1] == {"role": "user", "content": "next question"}


def test_cli_parse_args() -> None:
    args = parse_args(
        [
            "--model-id",
            "org/model",
            "--memory-turns",
            "6",
            "--host",
            "0.0.0.0",
            "--port",
            "8080",
            "--share",
        ]
    )
    assert args.model_id == "org/model"
    assert args.memory_turns == 6
    assert args.host == "0.0.0.0"
    assert args.port == 8080
    assert args.share is True

    with pytest.raises(SystemExit):
        parse_args(["--memory-turns", "-1"])

    with pytest.raises(SystemExit):
        parse_args(["--port", "0"])


def _install_fake_ml_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    transformers_version: str = "4.56.0",
    stream_tokens: list[str] | None = None,
    generate_error: BaseException | None = None,
) -> dict[str, Any]:
    """Register minimal fake ``torch`` and ``transformers`` modules for CPU tests."""
    recorded: dict[str, Any] = {"end_called": False}

    class _FakeInputs(dict):
        def to(self, device: str) -> _FakeInputs:
            recorded["inputs_device"] = device
            return self

    class _FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"
        pad_token_id = 0
        eos_token_id = 0

        def __call__(self, prompt: str, return_tensors: str = "pt") -> _FakeInputs:
            recorded["prompt"] = prompt
            return _FakeInputs({"input_ids": [1, 2]})

    class _FakeModel:
        device = "cpu"

        def to(self, device: str) -> _FakeModel:
            self.device = device
            return self

        def eval(self) -> None:
            recorded["eval_called"] = True

        def generate(self, **kwargs: Any) -> None:
            recorded["generate_kwargs"] = kwargs
            if generate_error is not None:
                raise generate_error
            kwargs["streamer"]._tokens.extend(stream_tokens or ["Hi ", "there! User: extra"])

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> _FakeTokenizer:
            recorded["tokenizer_kwargs"] = kwargs
            return _FakeTokenizer()

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> _FakeModel:
            recorded["model_kwargs"] = kwargs
            return _FakeModel()

    class _FakeStreamer:
        def __init__(self, tokenizer: Any, **kwargs: Any) -> None:
            self._tokens: list[str] = []
            self._done = Event()

        def __iter__(self) -> Any:
            assert self._done.wait(timeout=5.0)
            yield from self._tokens

        def end(self) -> None:
            recorded["end_called"] = True
            self._done.set()

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        is_bf16_supported=lambda: False,
    )

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.__version__ = transformers_version
    fake_transformers.AutoTokenizer = _FakeAutoTokenizer
    fake_transformers.AutoModelForCausalLM = _FakeAutoModel
    fake_transformers.TextIteratorStreamer = _FakeStreamer

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return recorded


def test_chat_engine_stream_reply_greedy_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = _install_fake_ml_modules(
        monkeypatch,
        transformers_version="4.56.0",
        stream_tokens=["Hello ", "world! User: ignore"],
    )
    engine = ChatEngine(model_id="local/phi-2")
    mem = SimpleMemory(k=2)

    chunks = list(engine.stream_reply("Hi", "Be concise.", mem, max_tokens=64, temperature=0.0))
    assert chunks == ["Hello ", "Hello world!"]
    assert recorded["model_kwargs"]["dtype"] == "float32"
    assert "trust_remote_code" not in recorded["model_kwargs"]
    assert recorded["generate_kwargs"]["do_sample"] is False
    assert recorded["generate_kwargs"]["tokenizer"] is engine.tokenizer
    assert "User:" in recorded["generate_kwargs"]["stop_strings"]
    assert mem.load_memory_variables()["history"] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello world!"},
    ]


def test_chat_engine_legacy_dtype_and_error_propagation(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = _install_fake_ml_modules(
        monkeypatch,
        transformers_version="4.48.0",
        generate_error=RuntimeError("boom"),
    )
    engine = ChatEngine()
    mem = SimpleMemory(k=2)

    with pytest.raises(RuntimeError, match="boom"):
        list(engine.stream_reply("Hi", "Sys", mem, max_tokens=32, temperature=0.7))

    assert recorded["model_kwargs"]["torch_dtype"] == "float32"
    assert recorded["end_called"] is True
    assert len(mem) == 0

    with pytest.raises(ValueError, match="max_tokens must be > 0"):
        list(engine.stream_reply("Hi", "Sys", mem, max_tokens=0))


def test_extract_message_text_supports_str_and_gradio6_blocks() -> None:
    assert _extract_message_text("hello") == "hello"
    assert (
        _extract_message_text([{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}])
        == "hi there"
    )
    assert _extract_message_text(None) == ""


@pytest.mark.parametrize("supports_type", [True, False])
def test_build_demo_gradio_5_and_6_compatibility(
    monkeypatch: pytest.MonkeyPatch,
    supports_type: bool,
) -> None:
    captured: dict[str, Any] = {}

    class _FakeEvent:
        def then(self, fn: Any, inputs: Any, outputs: Any) -> _FakeEvent:
            captured[fn.__name__] = fn
            return self

    class _FakeComponent:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def click(self, fn: Any, inputs: Any, outputs: Any, **kwargs: Any) -> _FakeEvent:
            captured[fn.__name__] = fn
            captured.setdefault("click_kwargs", []).append(kwargs)
            return _FakeEvent()

        def submit(self, fn: Any, inputs: Any, outputs: Any) -> _FakeEvent:
            captured[fn.__name__] = fn
            return _FakeEvent()

    class _FakeBlocks:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeBlocks:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

    if supports_type:

        class _FakeChatbot(_FakeComponent):
            def __init__(self, *, label: str, height: int, type: str = "messages") -> None:
                captured["chatbot_kwargs"] = {"label": label, "height": height, "type": type}
    else:

        class _FakeChatbot(_FakeComponent):
            def __init__(self, *, label: str, height: int) -> None:
                captured["chatbot_kwargs"] = {"label": label, "height": height}

    fake_gr = types.ModuleType("gradio")
    fake_gr.Blocks = _FakeBlocks
    fake_gr.Row = _FakeBlocks
    fake_gr.Column = _FakeBlocks
    fake_gr.Chatbot = _FakeChatbot
    fake_gr.Markdown = _FakeComponent
    fake_gr.Textbox = _FakeComponent
    fake_gr.Button = _FakeComponent
    fake_gr.Slider = _FakeComponent
    fake_gr.State = lambda fn: fn()

    monkeypatch.setitem(sys.modules, "gradio", fake_gr)

    engine = ChatEngine()
    monkeypatch.setattr(engine, "stream_reply", lambda msg, sys_p, mem, **kw: iter([f"echo:{msg}"]))
    build_demo(engine, memory_turns=3)

    if supports_type:
        assert captured["chatbot_kwargs"]["type"] == "messages"
    else:
        assert "type" not in captured["chatbot_kwargs"]

    assert len(captured["click_kwargs"][-1]["cancels"]) == 2

    mem = SimpleMemory(k=3)
    results = list(
        captured["on_bot_reply"](
            [{"role": "user", "content": [{"type": "text", "text": "ping"}]}],
            "sys",
            64,
            0.0,
            mem,
        )
    )
    assert results[-1][0][-1]["content"] == "echo:ping"
    cleared_hist, cleared_status, _ = captured["on_clear"](mem)
    assert cleared_hist == []
    assert cleared_status == "Cleared!"
