from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import hashlib
import html
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence


PLACEHOLDER_KEY = "your_google_gemini_api_key_here"
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"
AVAILABLE_MODELS = [
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
]

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_RETRIEVER_K = 5
DEFAULT_MIN_SCORE = 0.30
DEFAULT_MMR_LAMBDA = 0.65

_API_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")
_WIN_TEMP_RE = re.compile(r"[A-Za-z]:\\(?:Users|Windows)\\[^\s'\"<>]+", re.IGNORECASE)
_POSIX_TEMP_RE = re.compile(r"/(?:tmp|var/folders|private/var)/[^\s'\"<>]+")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*$")
_CITE_TAG_RE = re.compile(r"\[(S\d+)\]")
_FOLLOWUP_DELIMITER = "---FOLLOWUPS---"


@dataclass(frozen=True)
class ChunkRecord:
    """Rich metadata representation of a single indexed document chunk."""

    chunk_id: str
    text: str
    doc_name: str
    doc_hash: str
    file_type: str
    page: int | None
    section: str | None
    chunk_index: int
    total_chunks: int
    char_start: int
    char_end: int
    token_estimate: int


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


def sanitize_error_text(text: str) -> str:
    """Redact API keys and absolute temp filesystem paths from error strings."""
    cleaned = str(text or "")
    cleaned = _API_KEY_RE.sub("[REDACTED]", cleaned)
    cleaned = _WIN_TEMP_RE.sub("[TEMP_PATH]", cleaned)
    cleaned = _POSIX_TEMP_RE.sub("[TEMP_PATH]", cleaned)
    return cleaned


def short_hash(data: bytes | str, length: int = 12) -> str:
    """Return a short SHA-256 hex digest for deduplication and stable IDs."""
    raw = data if isinstance(data, bytes) else data.encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:length]


def slugify_doc_name(doc_name: str, max_len: int = 24) -> str:
    """Convert a filename into a compact ASCII slug for deterministic chunk IDs."""
    base = doc_name.replace("\\", "/").rsplit("/", 1)[-1]
    stem = base.rsplit(".", 1)[0] if "." in base else base
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", stem.lower()).strip("-")
    if not slug:
        slug = "doc"
    return slug[:max_len].strip("-") or "doc"


def estimate_tokens(text: str) -> int:
    """Estimate token count from word count using a conservative 1.33 multiplier."""
    words = len((text or "").split())
    if words == 0:
        return 0
    return max(1, int(round(words * 1.33)))


def detect_file_type(filename: str) -> str:
    """Safely extract normalized file extension ('pdf', 'md', 'txt', or 'unknown')."""
    base = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if "." not in base:
        return "txt"
    ext = base.rsplit(".", 1)[-1].strip().lower()
    if ext in {"pdf", "md", "markdown", "txt"}:
        return "md" if ext == "markdown" else ext
    return ext or "txt"


def decode_text_bytes(raw_bytes: bytes) -> str:
    """Decode uploaded text/markdown bytes with fallback encodings."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def strip_repeated_headers_footers(pages: Sequence[str], threshold: float = 0.6) -> list[str]:
    """Remove repeated top/bottom chrome lines appearing on >threshold fraction of pages."""
    if len(pages) < 3:
        return list(pages)

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    non_empty_pages = 0

    for page_text in pages:
        lines = [ln.strip() for ln in (page_text or "").splitlines() if ln.strip()]
        if not lines:
            continue
        non_empty_pages += 1
        top_counts[lines[0]] += 1
        if len(lines) > 1:
            bottom_counts[lines[-1]] += 1

    if non_empty_pages < 3:
        return list(pages)

    min_hits = math.ceil(non_empty_pages * threshold)
    repeated_top = {line for line, count in top_counts.items() if count >= min_hits and len(line) <= 120}
    repeated_bottom = {line for line, count in bottom_counts.items() if count >= min_hits and len(line) <= 120}

    cleaned_pages: list[str] = []
    for page_text in pages:
        lines = (page_text or "").splitlines()
        while lines and lines[0].strip() in repeated_top:
            lines.pop(0)
        while lines and (not lines[0].strip()):
            lines.pop(0)
        while lines and lines[-1].strip() in repeated_bottom:
            lines.pop()
        while lines and (not lines[-1].strip()):
            lines.pop()
        cleaned_pages.append("\n".join(lines).strip())
    return cleaned_pages


def infer_section_heading(text: str) -> str | None:
    """Heuristically extract a short leading section title from a PDF/text block."""
    for line in (text or "").splitlines()[:4]:
        candidate = line.strip()
        if not candidate:
            continue
        md_match = _HEADING_RE.match(candidate)
        if md_match:
            return md_match.group(2).strip()[:80]
        if 4 <= len(candidate) <= 72 and not candidate.endswith((".", ",", ";", ":")):
            words = candidate.split()
            if 1 <= len(words) <= 10:
                return candidate
        break
    return None


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[tuple[str, int, int]]:
    """Split text on paragraph, line, or word boundaries keeping char offsets."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    chunk_size = max(120, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size // 2))

    if len(cleaned) <= chunk_size:
        return [(cleaned, 0, len(cleaned))]

    chunks: list[tuple[str, int, int]] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            window = cleaned[start:end]
            split_at = -1
            for sep in ("\n\n", "\n", ". ", " "):
                pos = window.rfind(sep)
                if pos >= int(chunk_size * 0.45):
                    split_at = pos + len(sep)
                    break
            if split_at > 0:
                end = start + split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append((piece, start, end))
        if end >= total_len:
            break
        next_start = max(start + 1, end - chunk_overlap)
        start = next_start
    return chunks


def split_markdown_by_headings(
    markdown_text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split Markdown hierarchically on headings preserving section breadcrumbs."""
    lines = (markdown_text or "").splitlines()
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str | None, list[str]]] = []
    buffer: list[str] = []

    def _current_breadcrumb() -> str | None:
        if not stack:
            return None
        return " > ".join(title for _, title in stack)

    def _flush() -> None:
        content = "\n".join(buffer).strip()
        if content:
            sections.append((_current_breadcrumb(), buffer.copy()))
        buffer.clear()

    for line in lines:
        match = _HEADING_RE.match(line.strip())
        if match:
            _flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            buffer.append(line)
        else:
            buffer.append(line)
    _flush()

    results: list[dict[str, Any]] = []
    cursor = 0
    for section, sec_lines in sections:
        section_text = "\n".join(sec_lines).strip()
        sub_chunks = _split_text_with_overlap(section_text, chunk_size, chunk_overlap)
        for piece, rel_start, rel_end in sub_chunks:
            results.append(
                {
                    "text": piece,
                    "section": section,
                    "page": None,
                    "char_start": cursor + rel_start,
                    "char_end": cursor + rel_end,
                }
            )
        cursor += len(section_text) + 1
    return results


def chunk_document_text(
    text: str,
    file_type: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Chunk Markdown or plain text into section-aware raw chunk dicts."""
    if file_type == "md":
        return split_markdown_by_headings(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    pieces = _split_text_with_overlap(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [
        {
            "text": piece,
            "section": infer_section_heading(piece),
            "page": None,
            "char_start": start,
            "char_end": end,
        }
        for piece, start, end in pieces
    ]


def enrich_chunks(
    raw_items: Sequence[dict[str, Any]],
    doc_name: str,
    doc_hash: str,
    file_type: str,
    seen_hashes: set[str] | None = None,
) -> tuple[list[ChunkRecord], int]:
    """Attach deterministic IDs and rich metadata while deduplicating exact chunk text.

    Returns (kept_records, deduped_count).
    """
    seen = seen_hashes if seen_hashes is not None else set()
    slug = slugify_doc_name(doc_name)
    unique_items: list[dict[str, Any]] = []
    deduped = 0

    for item in raw_items:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        norm = " ".join(text.split())
        content_hash = short_hash(norm, length=16)
        if content_hash in seen:
            deduped += 1
            continue
        seen.add(content_hash)
        unique_items.append({**item, "text": text})

    total = len(unique_items)
    records: list[ChunkRecord] = []
    for idx, item in enumerate(unique_items):
        page_val = item.get("page")
        page = int(page_val) if isinstance(page_val, int) else None
        if page is not None:
            chunk_id = f"{slug}-p{page}-c{idx}"
        else:
            chunk_id = f"{slug}-c{idx}"
        text = item["text"]
        char_start = int(item.get("char_start", 0))
        char_end = int(item.get("char_end", char_start + len(text)))
        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                text=text,
                doc_name=doc_name,
                doc_hash=doc_hash,
                file_type=file_type,
                page=page,
                section=item.get("section"),
                chunk_index=idx,
                total_chunks=total,
                char_start=char_start,
                char_end=char_end,
                token_estimate=estimate_tokens(text),
            )
        )
    return records, deduped


def normalize_faiss_score(distance: float, metric: str = "l2") -> float:
    """Map FAISS L2 distance or cosine/IP score into a normalized (0, 1] similarity score."""
    val = float(distance)
    if metric.lower() in {"cosine", "ip", "inner_product"}:
        return max(0.0, min(1.0, val))
    return 1.0 / (1.0 + max(0.0, val))


def assess_retrieval_confidence(
    scores: Sequence[float], min_score: float = DEFAULT_MIN_SCORE
) -> dict[str, Any]:
    """Bucket retrieval relevance scores into confidence levels."""
    valid_scores = [float(s) for s in scores if float(s) >= min_score]
    if not valid_scores:
        return {
            "level": "none",
            "top_score": round(max((float(s) for s in scores), default=0.0), 4),
            "mean_score": 0.0,
            "kept_count": 0,
        }
    top_score = max(valid_scores)
    mean_score = sum(valid_scores) / len(valid_scores)
    if top_score >= 0.65:
        level = "high"
    elif top_score >= 0.45:
        level = "medium"
    else:
        level = "low"
    return {
        "level": level,
        "top_score": round(top_score, 4),
        "mean_score": round(mean_score, 4),
        "kept_count": len(valid_scores),
    }


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Pure-Python cosine similarity between two equal-length float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def mmr_select(
    candidates: Sequence[Any],
    query_vec: Sequence[float],
    doc_vecs: Sequence[Sequence[float]],
    k: int = DEFAULT_RETRIEVER_K,
    lambda_mult: float = DEFAULT_MMR_LAMBDA,
) -> list[Any]:
    """Pure-Python Maximal Marginal Relevance selection for diverse retrieval."""
    if not candidates or k <= 0:
        return []
    n = min(len(candidates), len(doc_vecs))
    if n == 0:
        return []
    target_k = min(k, n)
    lam = max(0.0, min(1.0, float(lambda_mult)))

    rel_scores = [_cosine_similarity(query_vec, doc_vecs[i]) for i in range(n)]
    selected_indices: list[int] = []
    remaining = list(range(n))

    first = max(remaining, key=lambda i: rel_scores[i])
    selected_indices.append(first)
    remaining.remove(first)

    while remaining and len(selected_indices) < target_k:
        best_idx = max(
            remaining,
            key=lambda i: (
                lam * rel_scores[i]
                - (1.0 - lam) * max(_cosine_similarity(doc_vecs[i], doc_vecs[j]) for j in selected_indices)
            ),
        )
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    return [candidates[i] for i in selected_indices]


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


def _doc_page_label(meta: dict[str, Any]) -> int | None:
    """Return 1-indexed page number if present, respecting already-normalized metadata."""
    page = meta.get("page")
    if not isinstance(page, int):
        return None
    if meta.get("page_indexed") is True:
        return page
    return page + 1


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
        page_num = _doc_page_label(meta)
        page_suffix = f" (Page {page_num})" if page_num is not None else ""
        blocks.append(f"[{source_name}{page_suffix}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def format_numbered_context(scored_items: Sequence[dict[str, Any]]) -> str:
    """Format retrieved chunks with [S1]..[Sn] markers, section breadcrumbs, and scores."""
    blocks: list[str] = []
    for idx, item in enumerate(scored_items, start=1):
        sid = item.get("source_id") or f"S{idx}"
        doc_name = str(item.get("doc_name") or "Document")
        page = item.get("page")
        section = item.get("section")
        score = item.get("score")
        header_parts = [f"[{sid}] {doc_name}"]
        if isinstance(page, int):
            header_parts.append(f"Page {page}")
        if section:
            header_parts.append(f'"{section}"')
        header = " · ".join(header_parts)
        if isinstance(score, (int, float)):
            header += f" (relevance: {float(score):.2f})"
        text = str(item.get("text") or "").strip()
        blocks.append(f"{header}\n{text}")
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
        page_num = _doc_page_label(meta)
        if page_num is not None:
            label = f"{doc_name} · Page {page_num}" if doc_name else f"Page {page_num}"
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


def extract_cited_ids(text: str) -> list[str]:
    """Extract unique [S1], [S2], ... citation tags in order of appearance."""
    seen: set[str] = set()
    found: list[str] = []
    for match in _CITE_TAG_RE.finditer(text or ""):
        sid = match.group(1)
        if sid not in seen:
            seen.add(sid)
            found.append(sid)
    return found


def linkify_inline_citations(
    text: str, msg_idx: int, valid_ids: Iterable[str]
) -> tuple[str, list[str]]:
    """Convert valid [Sx] tags into safe HTML anchor pills and return any invalid tags."""
    valid_set = set(valid_ids)
    invalid: list[str] = []
    parts: list[str] = []
    last_end = 0
    raw = text or ""

    for match in _CITE_TAG_RE.finditer(raw):
        parts.append(html.escape(raw[last_end : match.start()]))
        sid = match.group(1)
        if sid in valid_set:
            parts.append(
                f'<a class="dm-cite-pill" href="#dm-src-{int(msg_idx)}-{sid}">{sid}</a>'
            )
        else:
            if sid not in invalid:
                invalid.append(sid)
            parts.append(
                f'<span class="dm-cite-pill dm-cite-invalid" title="Unverified source">{sid}?</span>'
            )
        last_end = match.end()

    parts.append(html.escape(raw[last_end:]))
    return "".join(parts), invalid


def split_answer_and_followups(raw_text: str, max_items: int = 3) -> tuple[str, list[str]]:
    """Split a model response on ---FOLLOWUPS--- and return (answer_text, follow_up_questions)."""
    text = (raw_text or "").strip()
    if _FOLLOWUP_DELIMITER not in text:
        return text, []

    answer_part, followup_part = text.split(_FOLLOWUP_DELIMITER, 1)
    follow_ups: list[str] = []
    for line in followup_part.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if not cleaned:
            continue
        if len(cleaned) > 120:
            cleaned = cleaned[:117].rstrip() + "..."
        follow_ups.append(cleaned)
        if len(follow_ups) >= max_items:
            break
    return answer_part.strip(), follow_ups


def build_corpus_summary(doc_details: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate corpus metrics for the Knowledge Base analytics panel."""
    total_files = len(doc_details)
    total_pages = sum(int(d.get("pages", 0)) for d in doc_details)
    total_chunks = sum(int(d.get("chunks", 0)) for d in doc_details)
    total_chars = sum(int(d.get("chars", 0)) for d in doc_details)
    total_tokens = int(round(total_chars / 4)) if total_chars else 0
    avg_chars = int(round(total_chars / total_chunks)) if total_chunks else 0

    ext_counts: Counter[str] = Counter()
    for d in doc_details:
        ext = str(d.get("ext", "txt")).lower().lstrip(".")
        ext_counts[ext] += 1

    return {
        "total_files": total_files,
        "total_pages": total_pages,
        "total_chunks": total_chunks,
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "avg_chars_per_chunk": avg_chars,
        "ext_counts": dict(ext_counts),
    }


def format_agent_trace_markdown(steps: Sequence[Any]) -> str:
    """Render agent execution steps as compact Markdown for reports/downloads."""
    if not steps:
        return "_No agent trace recorded._"
    lines: list[str] = []
    for step in steps:
        if isinstance(step, dict):
            label = step.get("label") or step.get("agent", "Agent")
            status = step.get("status", "ok")
            duration = step.get("duration_ms", 0)
            summary = step.get("summary", "")
        else:
            label = getattr(step, "label", getattr(step, "agent", "Agent"))
            status = getattr(step, "status", "ok")
            duration = getattr(step, "duration_ms", 0)
            summary = getattr(step, "summary", "")
        lines.append(f"- **{label}** (`{status}`, {duration}ms): {summary}")
    return "\n".join(lines)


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


def export_chat_markdown(
    messages: list,
    sources_by_msg: dict[int, list] | None = None,
    model_name: str | None = None,
    index_stats: dict[str, Any] | None = None,
) -> str:
    """Export conversation history with metadata header and source appendix."""
    lines: list[str] = [
        "# DocMind Studio Conversation",
        "",
        f"- **Exported:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    if model_name:
        lines.append(f"- **Model:** `{model_name}`")
    if index_stats and index_stats.get("files"):
        lines.append(f"- **Indexed Documents:** {', '.join(index_stats['files'])}")
    lines.append("")
    lines.append("---")
    lines.append("")

    sources_map = sources_by_msg or {}
    for idx, msg in enumerate(messages):
        msg_type = getattr(msg, "type", "")
        if msg_type == "system":
            continue
        role = "You" if msg_type == "human" else "DocMind"
        lines.append(f"### {role}")
        lines.append("")
        lines.append(str(getattr(msg, "content", "")))
        lines.append("")
        snippets = sources_map.get(idx) if msg_type != "human" else None
        if snippets:
            lines.append("**Sources:**")
            for entry in snippets:
                if isinstance(entry, dict):
                    sid = entry.get("source_id", "")
                    label = entry.get("label", "Source")
                    excerpt = entry.get("excerpt", "")
                    prefix = f"[{sid}] " if sid else ""
                    lines.append(f"- {prefix}**{label}**: {excerpt}")
                elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
                    lines.append(f"- **{entry[0]}**: {entry[1]}")
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def export_session_json(
    messages: list,
    sources_by_msg: dict[int, list] | None = None,
    agent_runs: list[dict[str, Any]] | None = None,
) -> str:
    """Export conversation messages, sources, and agent trace runs as UTF-8 JSON."""
    serialized_messages = []
    for idx, msg in enumerate(messages):
        msg_type = getattr(msg, "type", "")
        if msg_type == "system":
            continue
        entry: dict[str, Any] = {
            "index": idx,
            "role": "user" if msg_type == "human" else "assistant",
            "content": str(getattr(msg, "content", "")),
        }
        if sources_by_msg and idx in sources_by_msg:
            raw_sources = sources_by_msg[idx]
            norm_sources = []
            for s in raw_sources:
                if isinstance(s, dict):
                    norm_sources.append(s)
                elif isinstance(s, (tuple, list)) and len(s) >= 2:
                    norm_sources.append({"label": s[0], "excerpt": s[1]})
            entry["sources"] = norm_sources
        serialized_messages.append(entry)

    payload = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "messages": serialized_messages,
        "agent_runs": agent_runs or [],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def classify_error_message(exc: Exception) -> str:
    """Map model/API exceptions to clear, sanitized, user-facing error messages."""
    text = sanitize_error_text(str(exc)).lower()
    if any(tok in text for tok in ("api key", "api_key", "401", "403", "permission denied", "unauthenticated")):
        return "API key is invalid or unauthorized. Verify your Gemini API key in the sidebar."
    if any(tok in text for tok in ("quota", "rate limit", "limit", "429", "resource_exhausted")):
        return "API rate limit or quota reached. Wait a moment or switch to a lighter model."
    if "timeout" in text or "deadline exceeded" in text:
        return "Request timed out. Please try again."
    if ("model" in text and any(tok in text for tok in ("not found", "unsupported", "deprecated"))) or "not found" in text:
        return "Selected model is unavailable. Choose another Gemini model in the sidebar."
    return "Unable to generate a response. Verify your API key and selected model."


_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "how", "what", "when", "where", "why", "which", "does",
    "into", "over", "about", "your", "their", "them", "they", "will", "would",
    "could", "should", "can", "also", "more", "than", "then", "not", "but", "our",
    "out", "use", "using", "used",
}


def highlight_query_terms(text: str, query: str | None = None, max_terms: int = 8) -> str:
    """Escape text for HTML and wrap matched query tokens in <mark class="dm-hl"> tags.

    Matches against the raw text before escaping so HTML entities (&amp;, &quot;,
    &lt;, &gt;) are never matched or corrupted.
    """
    raw_text = str(text or "")
    if not query:
        return html.escape(raw_text)

    seen: set[str] = set()
    terms: list[str] = []
    for token in re.findall(r"[A-Za-z0-9_]{2,}", query.lower()):
        if token in _STOP_WORDS or token in seen:
            continue
        seen.add(token)
        terms.append(token)
        if len(terms) >= max_terms:
            break

    if not terms:
        return html.escape(raw_text)

    # Sort longest first so substrings don't shadow fuller matches
    terms.sort(key=len, reverse=True)
    pattern = re.compile(
        r"(" + "|".join(re.escape(t) for t in terms) + r")",
        re.IGNORECASE,
    )
    parts: list[str] = []
    last_end = 0
    for match in pattern.finditer(raw_text):
        parts.append(html.escape(raw_text[last_end : match.start()]))
        parts.append(f'<mark class="dm-hl">{html.escape(match.group(0))}</mark>')
        last_end = match.end()
    parts.append(html.escape(raw_text[last_end:]))
    return "".join(parts)


def chunk_preview_rows(
    chunks: Sequence[dict[str, Any]],
    search_query: str = "",
    doc_name: str = "",
    file_type: str = "",
    max_rows: int = 100,
) -> list[dict[str, Any]]:
    """Filter and normalize chunk metadata dicts for the Knowledge Base Chunk Explorer."""
    q = (search_query or "").strip().lower()
    target_doc = (doc_name or "").strip()
    target_ext = (file_type or "").strip().lower().lstrip(".")

    rows: list[dict[str, Any]] = []
    for ch in chunks:
        c_doc = str(ch.get("doc_name") or "Document")
        c_ext = str(ch.get("file_type") or detect_file_type(c_doc)).lower().lstrip(".")
        c_section = str(ch.get("section") or "")
        c_text = str(ch.get("text") or "").strip()
        c_id = str(ch.get("chunk_id") or "")

        if target_doc and target_doc != "All documents" and c_doc != target_doc:
            continue
        if target_ext and target_ext != "all" and c_ext != target_ext:
            continue
        if q:
            haystack = f"{c_id} {c_doc} {c_section} {c_text}".lower()
            if q not in haystack:
                continue

        token_est = ch.get("token_estimate")
        if not isinstance(token_est, int) or token_est <= 0:
            token_est = estimate_tokens(c_text)

        rows.append(
            {
                "chunk_id": c_id,
                "doc_name": c_doc,
                "file_type": c_ext,
                "page": ch.get("page") if isinstance(ch.get("page"), int) else None,
                "section": c_section or None,
                "token_estimate": token_est,
                "char_len": len(c_text),
                "text": c_text,
            }
        )
        if len(rows) >= max(1, int(max_rows)):
            break
    return rows


def validate_demo_workspace(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate structure and citation integrity of a demo_data workspace bundle."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return False, ["Demo bundle must be a JSON object."]

    for key in ("corpus_name", "documents", "chunks", "replays"):
        if key not in data:
            errors.append(f"Missing required key: {key}")

    docs = data.get("documents")
    chunks = data.get("chunks")
    replays = data.get("replays")

    if not isinstance(docs, list) or not docs:
        errors.append("documents must be a non-empty list.")
    if not isinstance(chunks, list) or not chunks:
        errors.append("chunks must be a non-empty list.")
    if not isinstance(replays, list) or not replays:
        errors.append("replays must be a non-empty list.")

    if errors:
        return False, errors

    chunk_ids = {str(c.get("chunk_id") or "") for c in chunks}
    chunk_ids.discard("")
    if len(chunk_ids) != len(chunks):
        errors.append("Every chunk must have a unique non-empty chunk_id.")

    for replay in replays:
        rid = str(replay.get("id") or "<unnamed>")
        evidence = replay.get("evidence") or []
        valid_sids = {str(e.get("source_id") or "") for e in evidence}
        for ev in evidence:
            if str(ev.get("chunk_id") or "") not in chunk_ids:
                errors.append(f"Replay '{rid}' references unknown chunk_id '{ev.get('chunk_id')}'.")
        cited = extract_cited_ids(str(replay.get("final_markdown") or ""))
        for sid in cited:
            if sid not in valid_sids:
                errors.append(f"Replay '{rid}' cites unknown source_id '{sid}'.")

    return len(errors) == 0, errors


def load_demo_workspace(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the bundled zero-key sample workspace JSON."""
    target = Path(path) if path is not None else (Path(__file__).resolve().parent / "demo_data" / "sample_workspace.json")
    raw = target.read_text(encoding="utf-8")
    data = json.loads(raw)
    ok, errors = validate_demo_workspace(data)
    if not ok:
        raise ValueError(f"Invalid demo workspace bundle: {'; '.join(errors)}")
    return data
