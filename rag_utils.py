from typing import Iterable


PLACEHOLDER_KEY = "your_google_gemini_api_key_here"


def validate_api_key(api_key: str | None) -> tuple[str, str | None]:
    """Validate a Google Gemini API key. Returns (level, message) where level is 'ok'|'warn'|'error'|'info'."""
    key = (api_key or "").strip()
    if not key or key == PLACEHOLDER_KEY:
        return "info", "Enter your API key to start chatting."
    if len(key) < 20:
        return "error", "This API key looks too short. Please check it."
    if not key.startswith("AIza"):
        return "warn", "This doesn't look like a Google API key. Double-check it."
    return "ok", "API key set for this session."


def format_docs(retrieved_docs: Iterable) -> str:
    """Join retrieved LangChain document contents into a single context block."""
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def format_sources(retrieved_docs: Iterable) -> list[str]:
    """Return deduplicated human-readable source labels (e.g., 'Page 3') from retrieved docs."""
    seen: set[str] = set()
    labels: list[str] = []
    for doc in retrieved_docs:
        meta = getattr(doc, "metadata", {}) or {}
        if "page" in meta and isinstance(meta["page"], int):
            label = f"Page {meta['page'] + 1}"
        elif meta.get("source"):
            label = str(meta["source"]).replace("\\", "/").rsplit("/", 1)[-1]
        else:
            label = "Document chunk"
        if label not in seen:
            seen.add(label)
            labels.append(label)
    return labels


def export_chat_history(messages: list) -> str:
    """Format non-system chat messages as plain text for download."""
    lines: list[str] = []
    for msg in messages:
        msg_type = getattr(msg, "type", "")
        if msg_type == "system":
            continue
        role = "User" if msg_type == "human" else "Assistant"
        lines.append(f"{role}: {msg.content}\n")
    return "\n".join(lines)


def classify_error_message(exc: Exception) -> str:
    """Map model/API exceptions to clear user-facing error messages."""
    text = str(exc).lower()
    if "not found" in text or "invalid" in text:
        return "❌ This model is not available. Please select a different model."
    if "quota" in text or "limit" in text:
        return "📊 API quota exceeded. Please try again later or use a different model."
    if "timeout" in text:
        return "⏱️ Request timed out. Try a different model or try again."
    return "❌ An error occurred. Try selecting a different model or check your API key."
