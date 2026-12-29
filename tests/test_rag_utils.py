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
