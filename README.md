# DocMind

**Grounded Multi-LLM Document Workspace** — upload PDF, Markdown, or text files and get calm, verifiable answers with clickable inline `[1]` citations, built with React, TypeScript, Tailwind CSS, and FastAPI.

[![Live on GitHub Pages](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-5e6ad2?style=for-the-badge)](https://parveenxkashyap.github.io/docs-mind-ai/)
[![CI](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)

---

## Live Demo (100% Free, Zero API Key Required)

**→ [https://parveenxkashyap.github.io/docs-mind-ai/](https://parveenxkashyap.github.io/docs-mind-ai/)**

Deployed automatically to **GitHub Pages** via [`.github/workflows/pages.yml`](.github/workflows/pages.yml). Click **Load sample workspace** to try the **FastAPI & RAG Architecture Pack** immediately with clickable `[1]` citations and the contextual **Source Viewer** drawer — no API key required.

When hosted statically on GitHub Pages, DocMind automatically uses its client-side standalone fallback:
- Bundled sample workspace (`frontend/src/data/sample_workspace.json`)
- Browser-side file upload (`.txt`, `.md`, basic `.pdf`), chunking, and TF-IDF retrieval
- Direct browser `fetch` for **Google Gemini**, **Groq**, **OpenRouter**, **OpenAI**, and local **Ollama** (`http://localhost:11434`)
- Clear inline guidance for **Anthropic** (which requires the local FastAPI backend due to browser CORS)

---

## Features

- **2-Panel Restraint + Contextual Source Viewer** — default view shows only `Sources` (260px) and the spacious `Workspace` (`flex-1`). Clicking any `[1]` citation pill or source filename slides open the 380px `Source Viewer` drawer with highlighted passages and surrounding context.
- **Multi-LLM Provider Layer (`llm_providers.py`)** — unified stdlib-only abstraction for:
  - **Google Gemini** (free tier)
  - **Groq** (free tier, OpenAI-compatible)
  - **OpenRouter** (free models, OpenAI-compatible)
  - **Ollama** (100% free local inference at `http://localhost:11434`)
  - **OpenAI** & **Anthropic**
  - Keys stay strictly in session memory — never written to `os.environ` or logs.
- **Outcome-Based Answer Modes** — switch between **`Fast Answer`** (direct single-pass grounded answer) and **`Deep Analysis`** (5-agent research & citation verification via `agents.py` with a collapsed-by-default `Sources & Steps` disclosure).
- **Single-Port Local Server (`server.py`)** — FastAPI serves `/api/*` and the built `frontend/dist` at `/`.
- **Responsive Mobile Support** — slide-over `Sources` drawer and bottom-sheet `Source Viewer` verified at `390×844`.

---

## Local Setup (FastAPI + React)

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Build the React frontend

```bash
cd frontend
npm ci
npm run build
cd ..
```

### 3. Run on a single port

```bash
uvicorn server:app --port 8000
```

Open **http://127.0.0.1:8000**.

### Development mode (hot reload)

Run FastAPI on `:8000` and Vite on `:5173` (proxied automatically to `/api`):

```bash
uvicorn server:app --reload --port 8000
cd frontend && npm run dev
```

---

## Tests & Verification

```bash
python -m py_compile app.py rag_utils.py agents.py ui_theme.py llm_providers.py server.py
python -m pytest -v tests
cd frontend && npm run build
```

For GitHub Pages static build:

```bash
cd frontend
VITE_BASE=/docs-mind-ai/ npm run build
```

---

## API Endpoints (`server.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check and provider catalog |
| `GET` | `/api/providers` | Supported providers and models |
| `POST` | `/api/providers/validate` | Per-session API key or Ollama URL check |
| `GET` | `/api/sources` | List sources, active counts, and chunk counts |
| `POST` | `/api/sources` / `/api/sources/upload` | Fault-isolated `.pdf` / `.md` / `.txt` ingestion |
| `POST` | `/api/sources/sample` | Load `demo_data/sample_workspace.json` |
| `PATCH` | `/api/sources/{doc_hash}` | Toggle document active scope |
| `DELETE` | `/api/sources/{doc_hash}` | Remove document and chunks |
| `GET` | `/api/sources/{doc_hash}/chunks` | Sequential chunks for the Source Viewer |
| `POST` | `/api/chat` | Grounded `fast` or `deep` Q&A returning `[1]` citations |
| `POST` | `/api/export/markdown` | Export conversation as Markdown |

---

## Project Structure

```text
DocMind_AI/
├── llm_providers.py             # Stdlib-only multi-LLM provider abstraction (6 providers)
├── server.py                    # FastAPI backend + static frontend/dist host
├── rag_utils.py                 # Pure stdlib RAG chunking, scoring & demo loader
├── agents.py                    # Pure stdlib 5-agent verification engine
├── demo_data/
│   └── sample_workspace.json    # Zero-key sample corpus & replays
├── frontend/
│   ├── src/api/                 # FastAPI client + standalone GitHub Pages fallback
│   ├── src/components/          # TopBar, ProviderMenu, ApiKeyModal, SourcesPanel, Workspace, SourceViewerDrawer
│   ├── src/styles/tokens.css    # Obsidian design tokens
│   └── src/types/docmind.ts
├── tests/
│   ├── test_llm_providers.py    # Offline stdlib tests for all 6 providers
│   ├── test_server.py           # FastAPI endpoint integration tests
│   ├── test_rag_utils.py
│   ├── test_agents.py
│   └── test_overhaul.py
├── .github/workflows/
│   ├── ci.yml                   # Python tests + frontend build
│   └── pages.yml                # Free GitHub Pages deployment (VITE_BASE=/docs-mind-ai/)
├── app.py                       # Legacy Streamlit UI (retained for reference)
└── README.md
```

## License

MIT License.
