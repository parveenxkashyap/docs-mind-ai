# DocMind

An open, model-agnostic document workspace built with React, TypeScript, Tailwind CSS, and FastAPI. Chat directly or ground answers in PDF, Markdown, and text files with clickable `[1]` citations.

[![Live App](https://img.shields.io/badge/Live%20App-GitHub%20Pages-5e6ad2?style=for-the-badge)](https://parveenxkashyap.github.io/docs-mind-ai/)
[![CI](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)

## Live App

**[https://parveenxkashyap.github.io/docs-mind-ai/](https://parveenxkashyap.github.io/docs-mind-ai/)**

Deployed to GitHub Pages via [`.github/workflows/pages.yml`](.github/workflows/pages.yml). In standalone static mode you can connect **Google Gemini**, **Groq**, **OpenRouter**, **OpenAI**, local **Ollama** (`http://localhost:11434`), or any **Custom OpenAI-compatible** endpoint (LM Studio, vLLM, DeepSeek, Together, Mistral, etc.). **Anthropic** requires the local FastAPI backend due to browser CORS.

In standalone mode, uploaded `.txt`, `.md`, and basic `.pdf` files are chunked and retrieved directly in the browser. A sample corpus (`frontend/src/data/sample_workspace.json`) is also bundled for quick exploration.

## Features

- **Zero-source chat & grounded RAG** — start chatting immediately, or add PDF, Markdown, and text files to ground answers with clickable `[1]` citation pills.
- **Contextual Source Viewer** — clicking any `[1]` citation or source filename opens the `Source Viewer` drawer with highlighted passages and surrounding chunks.
- **Model-agnostic provider layer (`llm_providers.py`)** — stdlib-only abstraction supporting Google Gemini, Groq, OpenRouter, Ollama, OpenAI, Anthropic, and Custom OpenAI-compatible endpoints. API keys stay in session memory and are never written to `os.environ` or logs.
- **Answer modes** — switch between `Fast Answer` (single-pass grounded response) and `Deep Analysis` (multi-step research and citation verification via `agents.py`, with a collapsible `Sources & Steps` disclosure).
- **Single-port local server (`server.py`)** — FastAPI serves `/api/*` and the built `frontend/dist` at `/`.
- **Responsive layout** — slide-over `Sources` drawer and bottom-sheet `Source Viewer` on narrow viewports.

## Local Setup

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Build the frontend

```bash
cd frontend
npm ci
npm run build
cd ..
```

### 3. Start the server

```bash
uvicorn server:app --port 8000
```

Open **http://127.0.0.1:8000**.

### Development mode

Run the API and Vite dev server separately (Vite proxies `/api` to `:8000`):

```bash
uvicorn server:app --reload --port 8000
cd frontend && npm run dev
```

## Tests & Build

```bash
python -m py_compile rag_utils.py agents.py llm_providers.py server.py
python -m pytest -v tests
cd frontend && npx tsc --noEmit && npm run build
```

For the GitHub Pages build:

```bash
cd frontend
VITE_BASE=/docs-mind-ai/ npm run build
```

## API Endpoints (`server.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check and provider catalog |
| `GET` | `/api/providers` | Supported providers and models |
| `POST` | `/api/providers/validate` | Per-session API key or endpoint check |
| `GET` | `/api/sources` | List sources, active counts, and chunk counts |
| `POST` | `/api/sources` / `/api/sources/upload` | Fault-isolated `.pdf` / `.md` / `.txt` ingestion |
| `POST` | `/api/sources/sample` | Load `demo_data/sample_workspace.json` |
| `PATCH` | `/api/sources/{doc_hash}` | Toggle document active scope |
| `DELETE` | `/api/sources/{doc_hash}` | Remove document and chunks |
| `GET` | `/api/sources/{doc_hash}/chunks` | Sequential chunks for the Source Viewer |
| `POST` | `/api/chat` | Direct or grounded `fast` / `deep` Q&A returning `[1]` citations |
| `POST` | `/api/export/markdown` | Export conversation as Markdown |

## Architecture

```text
DocMind_AI/
├── llm_providers.py             # Stdlib-only multi-LLM provider layer (7 providers)
├── server.py                    # FastAPI backend + static frontend/dist host
├── rag_utils.py                 # Pure stdlib RAG chunking, scoring & sample loader
├── agents.py                    # Pure stdlib multi-step research & verification engine
├── demo_data/
│   └── sample_workspace.json    # Optional sample corpus & replays
├── frontend/
│   ├── src/api/                 # FastAPI client + standalone GitHub Pages fallback
│   ├── src/components/          # TopBar, ProviderMenu, ApiKeyModal, AddSourcesModal,
│   │                            # SourcesPanel, Workspace, Composer, SourceViewerDrawer
│   ├── src/data/                # Bundled sample_workspace.json for static mode
│   ├── src/styles/tokens.css    # Theme CSS custom properties
│   └── src/types/docmind.ts
├── tests/
│   ├── test_llm_providers.py    # Offline stdlib tests for all providers
│   ├── test_server.py           # FastAPI endpoint integration tests
│   ├── test_rag_utils.py
│   ├── test_agents.py
│   └── test_overhaul.py
├── .github/workflows/
│   ├── ci.yml                   # Python syntax check, pytest, and frontend build
│   └── pages.yml                # GitHub Pages deployment (VITE_BASE=/docs-mind-ai/)
└── README.md
```

## License

MIT License.
