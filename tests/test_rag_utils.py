from types import SimpleNamespace

import rag_utils


def test_validate_api_key_levels():
    assert rag_utils.validate_api_key("")[0] == "info"
    assert rag_utils.validate_api_key(rag_utils.PLACEHOLDER_KEY)[0] == "info"
    assert rag_utils.validate_api_key("short")[0] == "error"
    assert rag_utils.validate_api_key("not_aiza_but_long_enough_key")[0] == "warn"
    assert rag_utils.validate_api_key("AIzaSyDummyKeyWithEnoughLength123")[0] == "ok"


def test_format_docs_joins_page_content():
    docs = [SimpleNamespace(page_content="First chunk"), SimpleNamespace(page_content="Second chunk")]
    assert rag_utils.format_docs(docs) == "First chunk\n\nSecond chunk"


def test_export_chat_history_skips_system_messages():
    messages = [
        SimpleNamespace(type="system", content="System prompt"),
        SimpleNamespace(type="human", content="Hi"),
        SimpleNamespace(type="ai", content="Hello!"),
    ]
    exported = rag_utils.export_chat_history(messages)
    assert "System prompt" not in exported
    assert "User: Hi" in exported
    assert "Assistant: Hello!" in exported


def test_classify_error_message():
    assert "not available" in rag_utils.classify_error_message(RuntimeError("Model not found"))
    assert "quota exceeded" in rag_utils.classify_error_message(RuntimeError("Quota limit hit"))
    assert "timed out" in rag_utils.classify_error_message(TimeoutError("Request timeout"))
    assert "check your API key" in rag_utils.classify_error_message(RuntimeError("Unknown"))


def test_format_sources_deduplicates_and_formats_pages():
    docs = [
        SimpleNamespace(metadata={"page": 0}),
        SimpleNamespace(metadata={"page": 2}),
        SimpleNamespace(metadata={"page": 0}),
        SimpleNamespace(metadata={"source": "/tmp/notes.txt"}),
    ]
    assert rag_utils.format_sources(docs) == ["Page 1", "Page 3", "notes.txt"]
