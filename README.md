# Simple AI Chatbot using Phi-2

[![CI](https://github.com/arman1o1/simple-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/simple-chatbot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

A lightweight, fully local AI chatbot built with **Microsoft Phi-2** and **Gradio**, featuring token-by-token streaming, per-session rolling-window conversation memory (no LangChain, no external APIs, no databases), and a zero-dependency testable core.

![App Demo Interface](demo.png)

## Project Structure

```text
simple-chatbot/
├── .github/workflows/ci.yml     # Ruff lint/format + pytest matrix (Python 3.10-3.12)
├── app.py                       # Thin launcher entrypoint (`python app.py`)
├── demo.png                     # Gradio UI screenshot
├── explanation.md               # Architecture walkthrough notes
├── src/simple_chatbot/
│   ├── __init__.py              # Public package exports
│   ├── memory.py                # Per-session k-turn rolling conversation buffer
│   ├── prompting.py             # Phi-2 prompt builder & stop-marker response cleanup
│   ├── engine.py                # Lazy-loaded Transformers streaming inference engine
│   └── ui.py                    # Gradio Blocks interface & CLI entrypoint
├── tests/                       # CPU-only unit & CLI tests (no model download required)
├── LICENSE                      # MIT License
└── pyproject.toml               # Package metadata, optional extras & CLI scripts
```

## Installation

```bash
# Core package + dev/test tools (CPU-only, no PyTorch download)
pip install -e ".[dev]"

# Full Gradio + Phi-2 local inference stack
pip install -e ".[app]"
```

## Usage

Run the Gradio chatbot locally (either via the CLI entrypoint or `app.py`):

```bash
simple-chatbot
# or
python app.py
```

Override the model, memory window, server binding, or public sharing via CLI flags:

```bash
simple-chatbot --model-id microsoft/phi-2 --memory-turns 10 --host 127.0.0.1 --port 7860 --share
```

On first run, `microsoft/phi-2` downloads automatically from Hugging Face and Gradio prints the local URL (default `http://127.0.0.1:7860`).

## Development & Testing

```bash
ruff check src tests app.py
ruff format --check src tests app.py
pytest -v
```

## License

MIT License. See [LICENSE](LICENSE) for details. Model weights for [`microsoft/phi-2`](https://huggingface.co/microsoft/phi-2) are also released under the MIT License.
