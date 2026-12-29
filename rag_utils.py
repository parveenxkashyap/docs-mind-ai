from typing import Iterable


PLACEHOLDER_KEY = "your_google_gemini_api_key_here"
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"
AVAILABLE_MODELS = [
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
]


def validate_api_key(api_key: str | None) -> tuple[str, str | None]:
    """Validate a Google Gemini API key. Returns (level, message)."""
    key = (api_key or "").strip()
    if not key or key == PLACEHOLDER_KEY:
        return "info", "Add a Gemini API key to index documents and start chatting."
    if len(key) < 20:
        return "error", "API key appears too short. Please check the value."
    if not key.startswith("AIza"):
        return "warn", "Key does not start with 'AIza'. Double-check that it is a Gemini API key."
    return "ok", "API key active for this session."


def build_contextual_query(
    question: str, messages: list, max_turns: int = 2
) -> str:
    """Include recent user turns so follow-up questions retrieve relevant chunks."""
    cleaned = (question or "").strip()
    if not cleaned:
        return ""
    prior_user_turns = [
        msg.content.strip()
        for msg in messages
        if getattr(msg, "type", "") == "human" and getattr(msg, "content", "").strip()
    ]
    recent = prior_user_turns[-max_turns:] if max_turns > 0 else []
    if not recent:
        return cleaned
    return "\n".join(recent + [cleaned])


def format_docs(retrieved_docs: Iterable) -> str:
    """Join retrieved LangChain document contents into a single context block."""
    blocks = []
    for doc in retrieved_docs:
        meta = getattr(doc, "metadata", {}) or {}
        source_name = (
            str(meta.get("doc_name") or meta.get("source") or "Document")
            .replace("\\", "/")
            .rsplit("/", 1)[-1]
        )
        page_suffix = (
            f" (Page {meta['page'] + 1})"
            if isinstance(meta.get("page"), int)
            else ""
        )
        blocks.append(f"[{source_name}{page_suffix}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def format_sources(retrieved_docs: Iterable) -> list[str]:
    """Return deduplicated human-readable source labels from retrieved docs."""
    seen: set[str] = set()
    labels: list[str] = []
    for doc in retrieved_docs:
        meta = getattr(doc, "metadata", {}) or {}
        doc_name = (
            str(meta.get("doc_name") or meta.get("source") or "")
            .replace("\\", "/")
            .rsplit("/", 1)[-1]
        )
        if isinstance(meta.get("page"), int):
            label = f"{doc_name} · Page {meta['page'] + 1}" if doc_name else f"Page {meta['page'] + 1}"
        elif doc_name:
            label = doc_name
        else:
            label = "Document chunk"
        if label not in seen:
            seen.add(label)
            labels.append(label)
    return labels


def extract_source_snippets(
    retrieved_docs: Iterable, max_chars: int = 240
) -> list[tuple[str, str]]:
    """Return (source_label, truncated_excerpt) pairs for grounded citation display."""
    snippets: list[tuple[str, str]] = []
    for doc in retrieved_docs:
        label = format_sources([doc])[0]
        text = " ".join((getattr(doc, "page_content", "") or "").split())
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "..."
        if text:
            snippets.append((label, text))
    return snippets


def export_chat_history(messages: list) -> str:
    """Format non-system chat messages as clean Markdown for download."""
    lines: list[str] = ["# DocMind Conversation", ""]
    for msg in messages:
        msg_type = getattr(msg, "type", "")
        if msg_type == "system":
            continue
        role = "You" if msg_type == "human" else "DocMind"
        lines.append(f"**{role}**\n\n{msg.content}\n")
    return "\n".join(lines)


def classify_error_message(exc: Exception) -> str:
    """Map model/API exceptions to clear, user-facing error messages."""
    text = str(exc).lower()
    if "not found" in text or "invalid" in text:
        return "Selected model is unavailable. Choose another Gemini model in the sidebar."
    if "quota" in text or "limit" in text or "429" in text:
        return "API rate limit or quota reached. Wait a moment or switch to a lighter model."
    if "timeout" in text:
        return "Request timed out. Please try again."
    return "Unable to generate a response. Verify your API key and selected model."
