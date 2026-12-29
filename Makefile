.PHONY: install dev dev-api dev-web build build-pages test lint clean

PYTHON ?= python
NPM ?= npm

install:
	$(PYTHON) -m pip install -r requirements.txt
	cd frontend && $(NPM) ci

dev:
	@echo "Starting FastAPI (:8000) and Vite dev server..."
	$(PYTHON) -m uvicorn server:app --reload --port 8000 & \
	cd frontend && $(NPM) run dev

dev-api:
	$(PYTHON) -m uvicorn server:app --reload --port 8000

dev-web:
	cd frontend && $(NPM) run dev

build:
	cd frontend && npx tsc --noEmit && $(NPM) run build

build-pages:
	cd frontend && npx tsc --noEmit && VITE_BASE=/docs-mind-ai/ $(NPM) run build

lint:
	$(PYTHON) -m py_compile rag_utils.py agents.py llm_providers.py server.py

test: lint
	$(PYTHON) -m pytest -v tests

clean:
	rm -rf frontend/dist frontend/tsconfig.tsbuildinfo .pytest_cache __pycache__ tests/__pycache__
