"""Integration tests for FastAPI backend server.py."""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient

import server


@pytest.fixture()
def client():
    sid = "pytest-session"
    server.store.clear_session(sid)
    with TestClient(server.app) as c:
        c.headers.update({"X-DocMind-Session": sid})
        yield c
    server.store.clear_session(sid)


def test_health_and_providers(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["sample_available"] is True
    assert len(body["providers"]) == 7

    rp = client.get("/api/providers")
    assert rp.status_code == 200
    assert len(rp.json()["providers"]) == 7
    assert any(p["id"] == "custom" for p in rp.json()["providers"])


def test_sample_sources_toggle_chunks_and_chat(client):
    r = client.post("/api/sources/sample")
    assert r.status_code == 200
    data = r.json()
    assert len(data["sources"]) == 3
    assert data["total_chunks"] == 12
    first_hash = data["sources"][0]["hash"]

    # Inspect chunks
    rc = client.get(f"/api/sources/{first_hash}/chunks")
    assert rc.status_code == 200
    assert len(rc.json()["chunks"]) > 0

    # Fast Answer without API key
    rq_fast = client.post(
        "/api/chat",
        json={
            "question": "How does FastAPI validate requests and return 422 errors?",
            "mode": "fast",
        },
    )
    assert rq_fast.status_code == 200
    fast_body = rq_fast.json()
    assert fast_body["mode"] == "fast"
    assert "[1]" in fast_body["answer"]
    assert len(fast_body["citations"]) > 0
    assert fast_body["analysis"] is None

    # Deep Analysis without API key includes collapsible steps
    rq_deep = client.post(
        "/api/chat",
        json={
            "question": "When does verification trigger a revision loop?",
            "mode": "deep",
        },
    )
    assert rq_deep.status_code == 200
    deep_body = rq_deep.json()
    assert deep_body["mode"] == "deep"
    assert deep_body["analysis"] is not None
    assert len(deep_body["analysis"]["steps"]) > 0

    # Toggle inactive and delete
    rt = client.patch(f"/api/sources/{first_hash}", json={"active": False})
    assert rt.status_code == 200
    assert rt.json()["active_count"] == 2

    rd = client.delete(f"/api/sources/{first_hash}")
    assert rd.status_code == 200
    assert len(rd.json()["sources"]) == 2


def test_upload_markdown_and_reject_unsupported(client):
    files = [
        ("files", ("notes.md", b"# Architecture\n\nDocMind supports six LLM providers.\n", "text/markdown")),
        ("files", ("bad.exe", b"nope", "application/octet-stream")),
    ]
    r = client.post("/api/sources", files=files)
    assert r.status_code == 200
    body = r.json()
    assert len(body["added"]) == 1
    assert body["added"][0]["name"] == "notes.md"
    assert len(body["errors"]) == 1
    assert "Unsupported format" in body["errors"][0]["error"]


def test_chat_with_zero_sources(client, monkeypatch):
    # Without key -> clean 400 telling user to connect a model
    r_no_key = client.post("/api/chat", json={"question": "Hello!", "provider": "gemini"})
    assert r_no_key.status_code == 400
    assert "Connect an API key" in r_no_key.json()["detail"]

    # With key / custom endpoint -> direct LLM chat with 0 citations
    monkeypatch.setattr(
        server.llm_providers,
        "generate_text",
        lambda **kwargs: "Direct reply from LLM.",
    )
    r_live = client.post(
        "/api/chat",
        json={
            "question": "Hello!",
            "provider": "custom",
            "model": "deepseek-chat",
            "base_url": "https://api.deepseek.com/v1",
        },
    )
    assert r_live.status_code == 200
    body = r_live.json()
    assert body["answer"] == "Direct reply from LLM."
    assert body["citations"] == []
    assert body["used_llm"] is True


def test_export_markdown(client):
    r = client.post(
        "/api/export/markdown",
        json={
            "title": "Test Export",
            "messages": [
                {"role": "user", "content": "What is FastAPI?"},
                {
                    "role": "assistant",
                    "content": "FastAPI validates requests [1].",
                    "citations": [{"index": 1, "doc_name": "fastapi.pdf", "page": 1}],
                },
            ],
        },
    )
    assert r.status_code == 200
    assert "# Test Export" in r.text
    assert "fastapi.pdf" in r.text
