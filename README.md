# DocMind Studio

Grounded RAG & Multi-Agent Intelligence workbench over PDF, Markdown, and text documents using LangChain, FAISS, Altair, and Google Gemini (`models/gemini-embedding-001`).

[![CI](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/parveenxkashyap/docs-mind-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-v3.11+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.49.1-red.svg)
![LangChain](https://img.shields.io/badge/langchain-0.3.27-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
[![Live Demo](https://img.shields.io/badge/demo-online-green.svg)](https://docs-mind-ai.streamlit.app/)

## Overview

DocMind Studio combines an **Obsidian Studio** dark workbench UI with an upgraded RAG pipeline and an in-app **5-Agent Orchestration Engine**:

- **Dual Workspace Modes**
  - **Quick Q&A**: Single-pass streaming RAG with history-aware retrieval, inline `[S1]`/`[S2]` citations, and follow-up question chips.
  - **Multi-Agent Studio**: Coordinated 5-agent workflow (**Router/Manager -> Researcher -> Analyst <-> Verifier/Critic -> Synthesizer**) with an animated SVG/CSS pipeline, live activity feed, explicit handoffs, deterministic citation verification, and standalone Research Brief export.
- **Upgraded RAG Pipeline (`rag_utils.py`)**
  - Heading-aware Markdown splitting, PDF repeated header/footer stripping, encoding fallbacks (`utf-8` / `utf-8-sig` / `latin-1`), deterministic `ChunkRecord` metadata, and SHA-256 deduplication.
  - Dynamic **FAISS + Diverse (MMR)** retrieval with configurable `Top-K`, diversity `lambda`, minimum relevance score, and per-document filtering.
  - Fault-isolated multi-file indexing with sanitized error reporting and **explicit `google_api_key` plumbing** (zero `os.environ` secret mutation across concurrent sessions).
- **Knowledge Base & Analytics**
  - Bento document cards, corpus health metrics (estimated tokens, avg chars/chunk, file breakdown), and dark-theme Altair distribution charts.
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

### 3. Configure API Key

Create a `.env` file based on `.env.example`, or enter your Gemini API key directly in the sidebar:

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
│   └── config.toml         # Obsidian Studio dark base theme
├── .github/workflows/
│   └── ci.yml              # py_compile + stdlib pytest CI
├── app.py                  # Wide Streamlit Studio UI & session controller
├── rag_utils.py            # Pure stdlib RAG primitives, scoring, MMR, citations, exports
├── agents.py               # Pure stdlib 5-agent orchestration engine & brief exporter
├── ui_theme.py             # Obsidian Studio CSS tokens & XSS-safe HTML builders
├── book/
│   └── FastAPI Modern Python Web Development.pdf
├── notebooks/
│   └── rag_notebook.ipynb
├── tests/
│   ├── test_rag_utils.py   # RAG primitive unit tests
│   └── test_agents.py      # Mocked multi-agent orchestration unit tests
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
- Subject to Google Gemini API rate limits and quotas.

## License

MIT License.
