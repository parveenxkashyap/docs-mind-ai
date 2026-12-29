<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/docmind-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/docmind-logo-light.svg" />
    <img alt="DocMind" src="assets/docmind-logo-light.svg" width="248" />
  </picture>
</p>

<p align="center">
  <a href="https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml"><img src="https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://parveenxkashyap.github.io/docs-mind-ai/"><img src="https://img.shields.io/badge/GitHub%20Pages-Live-5e6ad2" alt="GitHub Pages" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white" alt="React 18" />
  <img src="https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript&logoColor=white" alt="TypeScript 5" />
  <img src="https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
</p>

<p align="center">
  <strong>An open, model-agnostic document workspace. Bring any model, verify every claim.</strong>
</p>

<p align="center">
  <a href="https://parveenxkashyap.github.io/docs-mind-ai/">Live App</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="SECURITY.md">Security</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<p align="center">
  <img src="assets/docmind-desktop.png" alt="DocMind workspace showing Sources panel, chat canvas, and provider switcher" width="100%" />
</p>

Chat directly with any model or upload PDF, Markdown, and text files to get answers grounded with clickable `[1]` citations. Clicking a citation opens the `Source Viewer` drawer with the exact highlighted passage and surrounding context.

## Quickstart

Try it instantly at **[parveenxkashyap.github.io/docs-mind-ai](https://parveenxkashyap.github.io/docs-mind-ai/)**, or run it locally in three steps:

### 1. Install dependencies

```bash
make install
```

### 2. Build the frontend

```bash
make build
```

### 3. Start the server

```bash
uvicorn server:app --port 8000
```

Open **http://127.0.0.1:8000**.

<details>
<summary>Without <code>make</code></summary>

```bash
pip install -r requirements.txt
cd frontend && npm ci && npm run build && cd ..
uvicorn server:app --port 8000
```

For hot-reload development, run `uvicorn server:app --reload --port 8000` alongside `cd frontend && npm run dev`.
</details>

## Bring Any Model

Switch providers and models at any time from the top-right menu. API keys live only in session memory—never written to `os.environ` or logs.

<p align="center">
  <img src="assets/docmind-provider-menu.png" alt="DocMind provider switcher showing Gemini, Groq, OpenRouter, Ollama, OpenAI, and Anthropic" width="90%" />
</p>

- **Browser (GitHub Pages):** Google Gemini, Groq, OpenRouter, OpenAI, local Ollama (`http://localhost:11434`), or any Custom OpenAI-compatible endpoint (LM Studio, vLLM, DeepSeek, Together, Mistral).
- **Local FastAPI server:** All of the above, plus **Anthropic** (which requires the local backend due to browser CORS).

## Two Answer Modes

- **Fast Answer** — single-pass grounded response with inline `[1]` citation pills.
- **Deep Analysis** — multi-step research and claim verification via `agents.py`, with a collapsible `Sources & Steps` disclosure.

## Architecture

```text
DocMind_AI/
├── server.py              # FastAPI API + static frontend/dist host
├── llm_providers.py       # Stdlib-only multi-provider layer (7 providers)
├── rag_utils.py           # Stdlib-only chunking, scoring & safe highlighting
├── agents.py              # Multi-step research & verification engine
├── frontend/              # React + TypeScript + Tailwind CSS UI
├── assets/                # Dark/light SVG logos and live screenshots
├── docs/architecture.md   # Runtime modes, module roles & API reference
├── tests/                 # Offline unit & FastAPI integration tests
├── .github/workflows/     # CI and GitHub Pages deployment
├── Makefile               # Unified install / dev / build / test commands
├── pyproject.toml         # Project metadata & pytest configuration
├── SECURITY.md            # Reporting & session-only key model
└── CONTRIBUTING.md        # Setup, checks & conventions
```

See [docs/architecture.md](docs/architecture.md) for the full API endpoint table and runtime modes.

## Development & Checks

```bash
make test          # py_compile + pytest -v tests
make build         # tsc --noEmit + Vite build (/)
make build-pages   # tsc --noEmit + Vite build (/docs-mind-ai/)
```

## Contributing & Security

- Found a bug or want to contribute? Read [CONTRIBUTING.md](CONTRIBUTING.md).
- Found a vulnerability? Report it privately via [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)
