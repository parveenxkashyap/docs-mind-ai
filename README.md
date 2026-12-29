# DocMind AI Studio

**Grounded RAG & 5-Agent Verification Workbench** for PDF, Markdown, and text documents — powered by Google Gemini (free tier), FAISS with MMR retrieval, and an animated 5-agent orchestration DAG.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-docs--mind--ai.streamlit.app-06B6D4?style=for-the-badge&logo=streamlit&logoColor=white)](https://docs-mind-ai.streamlit.app/)
[![CI](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.49.1-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3.27-1C3C3C)
![License](https://img.shields.io/badge/License-MIT-34D399)

---

## Live Demo (Zero API Key Required)

Explore the full workbench immediately in your browser — no signup or API key needed:

**→ [Launch DocMind AI Live Demo](https://docs-mind-ai.streamlit.app/)**

Click **Launch Demo Workspace** to explore the pre-indexed **FastAPI & RAG Architecture Pack**, interactive `[S1]`–`[S7]` citations with query-term highlighting, Knowledge Base analytics & Chunk Explorer, and a live replay of the 5-agent `Analyst ↔ Verifier` revision loop.

---

## 5-Agent Orchestration DAG

In **Multi-Agent Studio** mode (default), every question flows through a deterministic, inspectable 5-agent pipeline rendered as an interactive animated SVG graph:

```text
  ┌──────────┐    ┌───────────┐    ┌──────────┐    ┌──────────┐    ┌─────────────┐
  │  ROUTER  │───▶│ RETRIEVER │───▶│ ANALYST  │───▶│ VERIFIER │───▶│ SYNTHESIZER │
  │  Intent  │    │ FAISS+MMR │    │  Drafts  │    │  Audits  │    │   Polishes  │
  │  & Plan  │    │  Evidence │    │  [Sx]    │    │  Claims  │    │   Brief     │
  └──────────┘    └───────────┘    └────▲─────┘    └────┬─────┘    └─────────────┘
                                        │               │
                                        └─── REVISE ────┘
                                          (max 1 retry)
```

- **Router** — classifies query intent and decomposes complex prompts into targeted sub-queries.
- **Retriever** — runs multi-query **FAISS + MMR** search with configurable `Top-K`, diversity `lambda`, relevance threshold, and per-document filtering.
- **Analyst** — drafts structured answers grounded strictly in retrieved excerpts with inline `[Sx]` citations.
- **Verifier** — deterministically audits citation coverage and grounding score; triggers a revision pass back to **Analyst** (`REVISE → PASS`) when claims lack valid evidence.
- **Synthesizer** — polishes the final answer, extracts grounded follow-up questions, and produces an exportable **Research Brief (.md)**.

---

## Key Features

- **Zero-Key Demo Workspace (`demo_data/sample_workspace.json`)** — instant exploration with pre-chunked technical documentation and two interactive orchestration replays (`REVISE → PASS` and clean `PASS`).
- **Grounded `[Sx]` Citations & Live Inspector** — click any citation chip beneath an answer to inspect the exact source passage with `<mark>`-highlighted query terms and relevance score.
- **Upgraded RAG Core (`rag_utils.py`)** — heading-aware Markdown splitting, PDF repeated header/footer stripping, encoding fallbacks (`utf-8` / `utf-8-sig` / `latin-1`), deterministic `ChunkRecord` metadata, and SHA-256 deduplication.
- **Split-Pane Studio UI** — Obsidian dark theme, compact popover document uploader, mode switcher (`Multi-Agent Studio` / `Quick Q&A`), bottom-pinned chat composer, and tabbed **Evidence** / **Trace & Handoffs** inspector.
- **Knowledge Base & Chunk Explorer** — bento document cards, corpus health metrics, dark-theme Altair charts (**Chunks per Document** + **Token Distribution**), and a searchable, filterable **Chunk Explorer**.
- **Fault-Isolated & Session-Safe** — explicit `google_api_key` plumbing with zero `os.environ` secret mutation across concurrent sessions, sanitized error messages, and per-file indexing isolation.
- **One-Click Exports** — download **Chat Transcript (`.md`)**, **Session Data (`.json`)**, or **Research Brief (`.md`)** with verification scorecard, trace, handoffs, and evidence appendix.

---

## Free-Tier Stack

| Layer | Technology |
| :--- | :--- |
| **LLM (BYOK Free Tier)** | Google Gemini (`gemini-3-flash-preview` default, `gemini-2.5-flash`, `gemini-2.5-flash-lite`, `gemini-2.5-pro`) |
| **Embeddings** | `models/gemini-embedding-001` |
| **Vector Store** | FAISS (`faiss-cpu`) with Maximal Marginal Relevance (MMR) |
| **Orchestration & RAG** | Pure stdlib 5-agent engine (`agents.py`) + LangChain `0.3.27` |
| **UI & Visualization** | Streamlit `1.49.1`, Altair, interactive animated SVG DAG |

---

## Local Setup

### 1. Clone & Install

```bash
git clone https://github.com/parveenxkashyap/docs-mind-ai.git
cd docs-mind-ai
pip install -r requirements.txt
```

### 2. Configure API Key (Optional for Demo Mode)

Copy `.env.example` to `.env`, or paste your free-tier Google Gemini API key directly in the sidebar for live BYOK indexing and chat:

```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

### 3. Run the App

```bash
streamlit run app.py
```

### 4. Verify (Syntax + Tests)

```bash
python -m py_compile app.py rag_utils.py agents.py ui_theme.py
python -m pytest -v tests
```

---

## Default Retrieval Parameters

Tune live from the **Retrieval Settings** drawer in the sidebar:

```python
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
RETRIEVER_K = 5
MIN_SCORE = 0.30
MMR_LAMBDA = 0.65
```

---

## Project Structure

```text
DocMind_AI/
├── .streamlit/config.toml         # Obsidian Studio dark base theme
├── .github/workflows/ci.yml       # py_compile + stdlib pytest CI
├── demo_data/
│   └── sample_workspace.json      # Zero-key sample corpus & agent replays
├── app.py                         # Split-pane Streamlit Studio UI & session controller
├── agents.py                      # Pure stdlib 5-agent orchestration engine & brief exporter
├── rag_utils.py                   # Pure stdlib RAG primitives, highlighting, explorer & demo loader
├── ui_theme.py                    # Obsidian CSS tokens, data-URI SVG logos & interactive SVG DAG
├── tests/
│   ├── test_rag_utils.py          # RAG primitive unit tests
│   ├── test_agents.py             # Mocked multi-agent orchestration unit tests
│   └── test_overhaul.py           # Demo bundle, highlighter, chunk explorer & UI theme tests
├── requirements.txt
├── .env.example
└── README.md
```

---

## Limitations

- Supports text-based `.pdf`, `.md`, and `.txt` files only (no OCR for scanned image PDFs).
- Live BYOK queries are subject to Google Gemini API rate limits and free-tier quotas.

## License

MIT License.
