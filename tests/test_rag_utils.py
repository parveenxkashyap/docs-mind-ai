import json
from types import SimpleNamespace

import rag_utils


def test_validate_api_key_levels():
    assert rag_utils.validate_api_key("")[0] == "info"
    assert rag_utils.validate_api_key(rag_utils.PLACEHOLDER_KEY)[0] == "info"
    assert rag_utils.validate_api_key("short")[0] == "error"
    assert rag_utils.validate_api_key("not_aiza_but_long_enough_key")[0] == "warn"
    assert rag_utils.validate_api_key("AIzaSyDummyKeyWithEnoughLength123")[0] == "ok"


def test_build_contextual_query_appends_recent_user_turns():
    history = [
        SimpleNamespace(type="system", content="sys"),
        SimpleNamespace(type="human", content="What is FastAPI?"),
        SimpleNamespace(type="ai", content="A Python web framework."),
    ]
    query = rag_utils.build_contextual_query("How does it validate inputs?", history)
    assert "What is FastAPI?" in query
    assert "How does it validate inputs?" in query


def test_format_docs_and_sources_include_doc_name_and_page():
    docs = [
        SimpleNamespace(page_content="First chunk", metadata={"doc_name": "guide.pdf", "page": 0}),
        SimpleNamespace(page_content="Second chunk", metadata={"doc_name": "guide.pdf", "page": 2}),
        SimpleNamespace(page_content="Duplicate page", metadata={"doc_name": "guide.pdf", "page": 0}),
        SimpleNamespace(page_content="Notes chunk", metadata={"source": "/tmp/notes.txt"}),
    ]
    formatted = rag_utils.format_docs(docs[:2])
    assert "[guide.pdf (Page 1)]" in formatted
    assert "First chunk" in formatted
    assert rag_utils.format_sources(docs) == [
        "guide.pdf · Page 1",
        "guide.pdf · Page 3",
        "notes.txt",
    ]


def test_extract_source_snippets_truncates_cleanly():
    docs = [
        SimpleNamespace(
            page_content="Word " * 100,
            metadata={"doc_name": "report.pdf", "page": 1},
        )
    ]
    snippets = rag_utils.extract_source_snippets(docs, max_chars=40)
    assert len(snippets) == 1
    label, text = snippets[0]
    assert label == "report.pdf · Page 2"
    assert text.endswith("...")
    assert len(text) <= 43


def test_export_chat_history_skips_system_messages():
    messages = [
        SimpleNamespace(type="system", content="System prompt"),
        SimpleNamespace(type="human", content="Hi"),
        SimpleNamespace(type="ai", content="Hello!"),
    ]
    exported = rag_utils.export_chat_history(messages)
    assert "System prompt" not in exported
    assert "**You**" in exported
    assert "**DocMind**" in exported


def test_classify_error_message():
    assert "unavailable" in rag_utils.classify_error_message(RuntimeError("Model not found"))
    assert "quota" in rag_utils.classify_error_message(RuntimeError("Quota limit hit"))
    assert "timed out" in rag_utils.classify_error_message(TimeoutError("Request timeout"))
    assert "Verify your API key" in rag_utils.classify_error_message(RuntimeError("Unknown"))


# ── New RAG Upgrade Tests ────────────────────────────────────────────────────


def test_split_markdown_by_headings_preserves_section_breadcrumbs():
    md = (
        "# Auth\n"
        "Intro text about auth.\n\n"
        "## OAuth2\n"
        "Use bearer tokens for API calls.\n\n"
        "## Sessions\n"
        "Store session IDs safely.\n"
    )
    chunks = rag_utils.split_markdown_by_headings(md, chunk_size=400, chunk_overlap=50)
    assert len(chunks) == 3
    assert chunks[0]["section"] == "Auth"
    assert chunks[1]["section"] == "Auth > OAuth2"
    assert chunks[2]["section"] == "Auth > Sessions"


def test_enrich_chunks_assigns_deterministic_ids_and_deduplicates():
    raw = [
        {"text": "Alpha content", "page": 1, "section": "Intro", "char_start": 0, "char_end": 13},
        {"text": "Alpha   content", "page": 1, "section": "Intro", "char_start": 0, "char_end": 15},
        {"text": "Beta content", "page": 2, "section": "Body", "char_start": 16, "char_end": 28},
    ]
    records, deduped = rag_utils.enrich_chunks(raw, "My Guide.pdf", "abc123def456", "pdf")
    assert deduped == 1
    assert len(records) == 2
    assert records[0].chunk_id == "my-guide-p1-c0"
    assert records[1].chunk_id == "my-guide-p2-c1"
    assert records[0].total_chunks == 2
    assert records[0].token_estimate >= 1

    md_raw = [{"text": "Markdown section body", "page": None, "section": "Setup", "char_start": 0, "char_end": 21}]
    md_records, _ = rag_utils.enrich_chunks(md_raw, "notes.md", "fff000111222", "md")
    assert md_records[0].chunk_id == "notes-c0"


def test_strip_repeated_headers_footers_removes_running_chrome():
    pages = [
        "DocMind Manual\nPage content one.\nConfidential Footer",
        "DocMind Manual\nPage content two.\nConfidential Footer",
        "DocMind Manual\nPage content three.\nConfidential Footer",
        "DocMind Manual\nPage content four.\nUnique Endnote",
    ]
    cleaned = rag_utils.strip_repeated_headers_footers(pages, threshold=0.6)
    assert all("DocMind Manual" not in p for p in cleaned)
    assert all("Confidential Footer" not in p for p in cleaned)
    assert "Unique Endnote" in cleaned[3]


def test_normalize_faiss_score_and_confidence_buckets():
    assert rag_utils.normalize_faiss_score(0.0, "l2") == 1.0
    assert abs(rag_utils.normalize_faiss_score(1.0, "l2") - 0.5) < 1e-6
    assert rag_utils.normalize_faiss_score(1.4, "cosine") == 1.0

    assert rag_utils.assess_retrieval_confidence([0.82, 0.70])["level"] == "high"
    assert rag_utils.assess_retrieval_confidence([0.55, 0.48])["level"] == "medium"
    assert rag_utils.assess_retrieval_confidence([0.38, 0.31])["level"] == "low"
    assert rag_utils.assess_retrieval_confidence([0.10, 0.20], min_score=0.35)["level"] == "none"


def test_mmr_select_prefers_diverse_relevant_chunks():
    candidates = ["A1", "A2_dup", "B_diverse"]
    query_vec = [1.0, 0.0]
    doc_vecs = [
        [1.0, 0.0],    # Exact match to query
        [0.99, 0.05],  # Almost duplicate of A1
        [0.55, 0.85],  # Relevant and much more diverse
    ]
    selected = rag_utils.mmr_select(candidates, query_vec, doc_vecs, k=2, lambda_mult=0.3)
    assert selected[0] == "A1"
    assert selected[1] == "B_diverse"


def test_format_numbered_context_includes_source_ids_and_scores():
    items = [
        {
            "source_id": "S1",
            "doc_name": "guide.pdf",
            "page": 4,
            "section": "Dependency Injection",
            "score": 0.78,
            "text": "FastAPI supports DI via Depends.",
        }
    ]
    ctx = rag_utils.format_numbered_context(items)
    assert '[S1] guide.pdf · Page 4 · "Dependency Injection" (relevance: 0.78)' in ctx
    assert "FastAPI supports DI via Depends." in ctx


def test_linkify_inline_citations_links_valid_and_flags_invalid():
    rendered, invalid = rag_utils.linkify_inline_citations(
        "Claim one [S1]. Bad claim [S99]. <script>alert(1)</script>",
        msg_idx=3,
        valid_ids={"S1"},
    )
    assert 'href="#dm-src-3-S1"' in rendered
    assert "dm-cite-invalid" in rendered
    assert invalid == ["S99"]
    assert "<script>" not in rendered


def test_split_answer_and_followups_extracts_max_three_questions():
    raw = (
        "FastAPI uses Pydantic for validation [S1].\n\n"
        "---FOLLOWUPS---\n"
        "- How are nested models validated?\n"
        "- What happens on validation errors?\n"
        "- Can custom validators be added?\n"
        "- Should be ignored fourth question?\n"
    )
    answer, fups = rag_utils.split_answer_and_followups(raw, max_items=3)
    assert answer == "FastAPI uses Pydantic for validation [S1]."
    assert len(fups) == 3
    assert fups[0] == "How are nested models validated?"


def test_sanitize_error_text_redacts_api_keys_and_temp_paths():
    raw = r"Error with key AIzaSySecretKey1234567890 at C:\Users\hp\AppData\Local\Temp\doc.pdf and /tmp/upload.txt"
    sanitized = rag_utils.sanitize_error_text(raw)
    assert "AIzaSySecretKey" not in sanitized
    assert "[REDACTED]" in sanitized
    assert r"C:\Users\hp" not in sanitized
    assert "/tmp/upload.txt" not in sanitized
    assert "[TEMP_PATH]" in sanitized


def test_classify_error_message_prioritizes_invalid_key_over_model():
    exc = RuntimeError("Invalid API key provided for Gemini request")
    msg = rag_utils.classify_error_message(exc)
    assert "API key is invalid" in msg


def test_export_chat_markdown_and_json_include_sources():
    messages = [
        SimpleNamespace(type="system", content="sys"),
        SimpleNamespace(type="human", content="What is RAG?"),
        SimpleNamespace(type="ai", content="Retrieval-Augmented Generation [S1]."),
    ]
    sources = {
        2: [{"source_id": "S1", "label": "guide.pdf · Page 1", "excerpt": "RAG combines search and generation."}]
    }
    md = rag_utils.export_chat_markdown(
        messages, sources_by_msg=sources, model_name="gemini-2.5-flash", index_stats={"files": ["guide.pdf"]}
    )
    assert "gemini-2.5-flash" in md
    assert "guide.pdf" in md
    assert "[S1]" in md
    assert "RAG combines search and generation." in md

    js = rag_utils.export_session_json(messages, sources_by_msg=sources, agent_runs=[{"title": "Brief"}])
    parsed = json.loads(js)
    assert len(parsed["messages"]) == 2
    assert parsed["messages"][1]["sources"][0]["source_id"] == "S1"
    assert parsed["agent_runs"][0]["title"] == "Brief"


def test_build_corpus_summary():
    details = [
        {"name": "a.pdf", "ext": "pdf", "pages": 10, "chunks": 20, "chars": 8000},
        {"name": "b.md", "ext": "md", "pages": 3, "chunks": 5, "chars": 2000},
    ]
    summary = rag_utils.build_corpus_summary(details)
    assert summary["total_files"] == 2
    assert summary["total_pages"] == 13
    assert summary["total_chunks"] == 25
    assert summary["total_tokens"] == 2500
    assert summary["ext_counts"] == {"pdf": 1, "md": 1}
