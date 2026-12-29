# Architecture

DocMind runs in two modes using the same React interface:

1. **Local full-stack mode (`server.py`)** — FastAPI serves `/api/*` and the built `frontend/dist` bundle from a single port (`:8000`). Supports all 7 providers including Anthropic.
2. **Standalone static mode (GitHub Pages)** — Vite builds `frontend/` with `VITE_BASE=/docs-mind-ai/`. Document chunking and retrieval run in the browser via `frontend/src/api/standalone.ts`, calling your chosen LLM provider directly (Gemini, Groq, OpenRouter, OpenAI, Ollama, or any Custom OpenAI-compatible endpoint).

## Core Modules

| Path | Responsibility |
| :--- | :--- |
| `llm_providers.py` | Stdlib-only multi-provider client (Gemini, Groq, OpenRouter, Ollama, OpenAI, Anthropic, Custom OpenAI-compatible). Session-scoped API keys. |
| `rag_utils.py` | Stdlib-only document chunking, lexical scoring, HTML-entity-safe highlighting, and workspace bundle validation. |
| `agents.py` | Multi-step research and claim verification engine for `Deep Analysis` mode, plus Markdown brief export. |
| `server.py` | FastAPI HTTP API for health, provider validation, fault-isolated uploads, chunk inspection, chat, and Markdown export. |
| `frontend/src/api/client.ts` | Backend API client with automatic fallback to `standalone.ts` when no backend is reachable. |
| `frontend/src/components/` | Monochrome Linear-inspired UI (`TopBar`, `ProviderMenu`, `ApiKeyModal`, `AddSourcesModal`, `SourcesPanel`, `Workspace`, `Composer`, `SourceViewerDrawer`). |

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check and provider catalog |
| `GET` | `/api/providers` | Supported providers and default models |
| `POST` | `/api/providers/validate` | Per-session API key or endpoint validation |
| `GET` | `/api/sources` | List uploaded sources, active scope, and chunk counts |
| `POST` | `/api/sources` / `/api/sources/upload` | Ingest `.pdf`, `.md`, or `.txt` files |
| `POST` | `/api/sources/sample` | Load `demo_data/sample_workspace.json` |
| `PATCH` | `/api/sources/{doc_hash}` | Toggle whether a document is active in chat |
| `DELETE` | `/api/sources/{doc_hash}` | Remove a document and its chunks |
| `GET` | `/api/sources/{doc_hash}/chunks` | Fetch sequential chunks for the `Source Viewer` drawer |
| `POST` | `/api/chat` | Direct or grounded `fast` / `deep` Q&A returning `[1]` citations |
| `POST` | `/api/export/markdown` | Export the current conversation as Markdown |
