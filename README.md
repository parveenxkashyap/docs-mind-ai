# DocMind Studio

Grounded RAG & Multi-Agent Intelligence workbench over PDF, Markdown, and text documents using LangChain, FAISS, Altair, and Google Gemini (`models/gemini-embedding-001`).

[![CI](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-v3.11+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.49.1-red.svg)
![LangChain](https://img.shields.io/badge/langchain-0.3.27-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
[![Live Demo](https://img.shields.io/badge/demo-online-green.svg)](https://docs-mind-ai.streamlit.app/)

## Live Demo

Try it live right now — **no API key required** for the built-in Demo Workspace:

**[DocsMind AI Live Demo -> https://docs-mind-ai.streamlit.app/](https://docs-mind-ai.streamlit.app/)**

Click **Launch Demo Workspace** to explore the pre-indexed FastAPI & RAG Architecture Pack, interactive `[S1]`–`[S7]` citations with highlighted passages, Knowledge Base analytics & Chunk Explorer, and an animated 5-agent `Analyst <-> Verifier` revision loop.

## Overview

DocMind Studio combines a refined **Obsidian Studio** split-pane command center with an upgraded RAG pipeline and an in-app **5-Agent Orchestration Engine**:

- **Zero-Key Demo Workspace (`demo_data/sample_workspace.json`)**
  - Instant exploration on arrival with pre-chunked technical docs and 2 interactive orchestration replays (`REVISE -> PASS` verification loop and clean `PASS` summary).
- **Split-Pane Studio & Top Command Bar**
  - Compact popover corpus uploader, mode toggle (`Multi-Agent Studio` default / `Quick Q&A`), bottom-pinned composer, and a **Tabbed Live Inspector** (**Evidence** with `<mark>`-highlighted query terms + **Trace & Handoffs** timeline).
- **Interactive Animated SVG 5-Agent DAG (`st.components.v1.html`)**
  - Coordinated workflow (**Router -> Researcher -> Analyst <-> Verifier -> Synthesizer**) rendered with curved bezier edges, animated packet pulses, a visible `Analyst <-> Verifier` revision-loop arc, click-to-inspect node details, deterministic citation verification, and standalone Research Brief export.
- **Knowledge Base & Chunk Explorer**
  - Bento document cards, corpus health metrics (estimated tokens, avg chars/chunk, file breakdown), dark-theme Altair charts (**Chunks per Document** + **Token Distribution**), and a searchable, filterable **Chunk Explorer**.
- **Upgraded RAG Pipeline (`rag_utils.py`)**
  - Heading-aware Markdown splitting, PDF repeated header/footer stripping, encoding fallbacks (`utf-8` / `utf-8-sig` / `latin-1`), deterministic `ChunkRecord` metadata, and SHA-256 deduplication.
  - Dynamic **FAISS + Diverse (MMR)** retrieval with configurable `Top-K`, diversity `lambda`, minimum relevance score, and per-document filtering.
  - Fault-isolated multi-file indexing with sanitized error reporting and **explicit `google_api_key` plumbing** (zero `os.environ` secret mutation across concurrent sessions).
- **Exports**
  - Download **Conversation Markdown** (with sources appendix), **Session JSON**, or **Research Brief Markdown** (scorecard, trace, handoffs, evidence appendix).

## Supported Gemini Models

- `gemini-3-flash-preview` (default)
- `gemini-2.5-flash`
- `gemini-2.5-flash-lite`
- `gemini-2.5-pro`

Embeddings use `models/gemini-embedding-001`.

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/parveenxkashyap/docs-mind-ai.git
cd docs-mind-ai
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Key (Optional for Demo Mode)

Create a `.env` file based on `.env.example`, or enter your Gemini API key directly in the sidebar for live BYOK indexing and chat:

```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

### 4. Run the App

```bash
streamlit run app.py
```

### 5. Run Tests (CI Parity)

```bash
python -m py_compile app.py rag_utils.py agents.py ui_theme.py
python -m pytest -v tests
```

## Project Structure

```text
DocMind_AI/
├── .streamlit/
│   └── config.toml                # Obsidian Studio dark base theme
├── .github/workflows/
│   └── ci.yml                     # py_compile + stdlib pytest CI
├── demo_data/
│   └── sample_workspace.json      # Zero-key sample corpus & agent replays
├── app.py                         # Split-pane Streamlit Studio UI & session controller
├── rag_utils.py                   # Pure stdlib RAG primitives, highlighting, explorer, demo loader
├── agents.py                      # Pure stdlib 5-agent orchestration engine & brief exporter
├── ui_theme.py                    # Obsidian CSS tokens, data-URI SVG logos & interactive SVG DAG
├── book/
│   └── FastAPI Modern Python Web Development.pdf
├── notebooks/
│   └── rag_notebook.ipynb
├── tests/
│   ├── test_rag_utils.py          # RAG primitive unit tests
│   ├── test_agents.py             # Mocked multi-agent orchestration unit tests
│   └── test_overhaul.py           # Demo bundle, highlighter, chunk explorer & UI theme tests
├── requirements.txt
├── .env.example
└── README.md
```

## Default Retrieval Parameters

```python
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
RETRIEVER_K = 5
MIN_SCORE = 0.30
MMR_LAMBDA = 0.65
```

All parameters can be tuned live from the **Retrieval Settings** drawer in the sidebar.

## Limitations

- Text-based `.pdf`, `.md`, and `.txt` files only (no OCR for scanned image PDFs).
- Subject to Google Gemini API rate limits and quotas when running live BYOK queries.

## License

MIT License.
