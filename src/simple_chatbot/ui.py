"""Gradio Blocks UI and CLI entrypoint for Simple AI Chatbot."""

from __future__ import annotations

import argparse
import inspect
from collections.abc import Iterator, Sequence
from typing import Any

from simple_chatbot.engine import DEFAULT_MODEL_ID, ChatEngine
from simple_chatbot.memory import SimpleMemory


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for launching the Gradio chatbot server."""
    parser = argparse.ArgumentParser(description="Launch Simple AI Chatbot (Phi-2 + Gradio).")
    parser.add_argument(
        "--model-id",
        "--model_id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model ID or local path to load.",
    )
    parser.add_argument(
        "--memory-turns",
        "--memory_turns",
        type=int,
        default=10,
        help="Number of user/assistant turns to retain per session.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind Gradio server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port number for Gradio server.",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )
    args = parser.parse_args(argv)
    if args.memory_turns < 0:
        parser.error("--memory-turns must be >= 0")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    return args


def _extract_message_text(content: Any) -> str:
    """Normalize Gradio 5 string content and Gradio 6 structured block content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif hasattr(item, "text"):
                parts.append(str(item.text))
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def append_user_message(
    message: str,
    history: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], str]:
    """Append a non-empty user message to Gradio chat history without mutating input."""
    cleaned = message.strip()
    if not cleaned:
        return "", list(history), ""
    return "", [*history, {"role": "user", "content": cleaned}], ""


def build_demo(engine: ChatEngine, *, memory_turns: int = 10) -> Any:
    """Construct the Gradio Blocks app with per-session isolated memory."""
    if memory_turns < 0:
        raise ValueError(f"memory_turns must be >= 0, got {memory_turns}.")

    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(
            'UI dependencies are missing. Install them with: pip install -e ".[app]"'
        ) from exc

    chatbot_kwargs: dict[str, Any] = {"label": "Chat", "height": 500}
    # Gradio 5 requires type="messages"; Gradio 6 removed the parameter and defaults to messages.
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        chatbot_kwargs["type"] = "messages"

    with gr.Blocks(title="Simple AI Chatbot") as demo:
        gr.Markdown(f"# Simple AI Chatbot ({engine.model_id})")
        session_memory = gr.State(lambda: SimpleMemory(k=memory_turns))

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(**chatbot_kwargs)
                msg = gr.Textbox(label="Message", placeholder="Type here...", lines=2)
                with gr.Row():
                    send_btn = gr.Button("Send", variant="primary", scale=2)
                    clear_btn = gr.Button("Clear", scale=1)

            with gr.Column(scale=1):
                gr.Markdown("### Settings")
                system_prompt = gr.Textbox(
                    label="System Prompt",
                    value="You are a helpful AI assistant. Give clear and concise answers.",
                    lines=3,
                )
                max_tokens = gr.Slider(64, 512, value=300, step=16, label="Max Tokens")
                temperature = gr.Slider(0.0, 1.5, value=0.7, step=0.1, label="Temperature")

                gr.Markdown("### Memory")
                memory_status = gr.Textbox(label="Status", value="Ready", interactive=False)

        def on_user_submit(
            message: str,
            history: list[dict[str, Any]] | None,
        ) -> tuple[str, list[dict[str, Any]], str]:
            return append_user_message(message, history or [])

        def on_bot_reply(
            history: list[dict[str, Any]] | None,
            sys_prompt: str,
            max_tok: int,
            temp: float,
            mem: SimpleMemory,
        ) -> Iterator[tuple[list[dict[str, Any]], str]]:
            current_history = list(history or [])
            if not current_history or current_history[-1].get("role") != "user":
                yield current_history, f"Memory: {len(mem)} messages"
                return

            user_msg = _extract_message_text(current_history[-1].get("content", "")).strip()
            if not user_msg:
                yield current_history, f"Memory: {len(mem)} messages"
                return

            current_history.append({"role": "assistant", "content": ""})

            for partial in engine.stream_reply(
                user_msg,
                sys_prompt,
                mem,
                max_tokens=int(max_tok),
                temperature=float(temp),
            ):
                current_history[-1]["content"] = partial
                yield current_history, f"Memory: {len(mem)} messages"

        def on_clear(mem: SimpleMemory) -> tuple[list[dict[str, Any]], str, SimpleMemory]:
            mem.clear()
            return [], "Cleared!", mem

        send_event = send_btn.click(
            on_user_submit, [msg, chatbot], [msg, chatbot, memory_status]
        ).then(
            on_bot_reply,
            [chatbot, system_prompt, max_tokens, temperature, session_memory],
            [chatbot, memory_status],
        )
        submit_event = msg.submit(
            on_user_submit, [msg, chatbot], [msg, chatbot, memory_status]
        ).then(
            on_bot_reply,
            [chatbot, system_prompt, max_tokens, temperature, session_memory],
            [chatbot, memory_status],
        )
        clear_btn.click(
            on_clear,
            [session_memory],
            [chatbot, memory_status, session_memory],
            cancels=[send_event, submit_event],
        )

    return demo


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for launching Simple AI Chatbot."""
    args = parse_args(argv)
    engine = ChatEngine(model_id=args.model_id)
    engine.load()
    demo = build_demo(engine, memory_turns=args.memory_turns)
    demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
