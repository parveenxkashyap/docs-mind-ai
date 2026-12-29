# Contributing to DocMind

Thanks for helping improve DocMind. Keep changes focused, tested, and consistent with the existing architecture.

## Development Setup

```bash
make install   # Install Python and frontend dependencies
make dev       # Run FastAPI (:8000) and Vite dev server (:5173)
```

If you do not have `make` installed, run the underlying commands directly:

```bash
pip install -r requirements.txt
cd frontend && npm ci
uvicorn server:app --reload --port 8000
# In a second terminal:
cd frontend && npm run dev
```

## Before Opening a Pull Request

Run the same checks enforced by CI:

```bash
make test      # py_compile + pytest -v tests
make build     # tsc --noEmit + Vite production build
```

For GitHub Pages compatibility, also verify the subpath build:

```bash
make build-pages
```

## Conventions

- **Backend (`*.py`):** Keep `rag_utils.py`, `agents.py`, and `llm_providers.py` stdlib-only so core logic stays fast, portable, and easy to test offline.
- **Security:** Never commit API keys, write request keys to `os.environ`, or log user secrets.
- **Frontend (`frontend/`):** Use existing CSS custom properties from `frontend/src/styles/tokens.css`. Keep components typed and free of TypeScript errors.
- **Commits:** Use clear, scoped messages (e.g., `fix(api): handle empty chunk query`, `docs: clarify ollama setup`).

## Pull Requests

1. Branch off `main`.
2. Add or update tests in `tests/` for behavioral changes.
3. Ensure `CI` passes cleanly before requesting review.
