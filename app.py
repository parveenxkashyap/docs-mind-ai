import asyncio
from datetime import datetime
import html
import importlib
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import altair as alt
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import agents
import rag_utils
import ui_theme

# Ensure Streamlit Cloud hot-reloads never keep stale local modules in sys.modules
_LOCAL_MTIMES: dict[str, int] = getattr(sys, "_docmind_local_mtimes", {})
sys._docmind_local_mtimes = _LOCAL_MTIMES
for _mod in (rag_utils, agents, ui_theme):
    _mod_path = getattr(_mod, "__file__", None)
    if _mod_path and os.path.exists(_mod_path):
        _mtime = os.stat(_mod_path).st_mtime_ns
        if _LOCAL_MTIMES.get(_mod.__name__) != _mtime:
            importlib.reload(_mod)
            _LOCAL_MTIMES[_mod.__name__] = _mtime


def _render_html(markup: str, target=None) -> None:
    """Render trusted HTML safely across Streamlit 1.38-1.49+."""
    dest = st if target is None else target
    html_fn = getattr(dest, "html", None)
    if callable(html_fn):
        html_fn(markup)
    else:
        dest.markdown(markup, unsafe_allow_html=True)


AVAILABLE_MODELS = rag_utils.AVAILABLE_MODELS
DEFAULT_EMBEDDING_MODEL = rag_utils.DEFAULT_EMBEDDING_MODEL
PLACEHOLDER_KEY = rag_utils.PLACEHOLDER_KEY
CHUNK_SIZE = rag_utils.DEFAULT_CHUNK_SIZE
CHUNK_OVERLAP = rag_utils.DEFAULT_CHUNK_OVERLAP
RETRIEVER_K = rag_utils.DEFAULT_RETRIEVER_K

DEFAULT_SYSTEM_MESSAGE = (
    "You are DocMind, a precise document analysis assistant. "
    "Answer questions using only the provided document excerpts. "
    "Cite supporting sources inline using their exact bracketed IDs (for example [S1], [S2]). "
    "Never invent source IDs that are not present in the context. "
    "If the answer is not present in the excerpts, state that clearly. "
    "At the very end of your response, append a newline followed by "
    "---FOLLOWUPS--- and 3 short, document-grounded follow-up questions as bullet items."
)

STARTER_PROMPTS = [
    "Summarize the key takeaways from the uploaded documents.",
    "Outline the main topics and structure covered.",
    "What concrete recommendations or action items are mentioned?",
    "Identify important terms, constraints, or caveats mentioned.",
]

DAG_HEIGHT = 248

load_dotenv()

try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())


def _get_demo_bundle() -> dict[str, Any]:
    """Load the bundled zero-key sample workspace JSON once per session."""
    if "_demo_bundle" not in st.session_state:
        st.session_state._demo_bundle = rag_utils.load_demo_workspace()
    return st.session_state._demo_bundle


def init_session_state() -> None:
    st.session_state.setdefault("messages", [SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)])
    st.session_state.setdefault("sources_by_msg", {})
    st.session_state.setdefault("index_stats", None)
    st.session_state.setdefault("doc_details", [])
    st.session_state.setdefault("doc_manifest", [])
    st.session_state.setdefault("chunk_records", [])
    st.session_state.setdefault("vector_store", None)
    st.session_state.setdefault("studio_mode", "Multi-Agent Studio")
    st.session_state.setdefault("demo_mode", False)
    st.session_state.setdefault("active_query", "")
    st.session_state.setdefault("chunk_size", CHUNK_SIZE)
    st.session_state.setdefault("chunk_overlap", CHUNK_OVERLAP)
    st.session_state.setdefault("retriever_k", RETRIEVER_K)
    st.session_state.setdefault("search_mode", "Diverse (MMR)")
    st.session_state.setdefault("mmr_lambda", rag_utils.DEFAULT_MMR_LAMBDA)
    st.session_state.setdefault("min_score", rag_utils.DEFAULT_MIN_SCORE)
    st.session_state.setdefault("doc_filter", [])
    st.session_state.setdefault("indexed_chunk_config", None)
    st.session_state.setdefault("active_citation", None)
    st.session_state.setdefault("follow_ups", [])
    st.session_state.setdefault("agent_pipeline_state", ui_theme.default_pipeline_state())
    st.session_state.setdefault("agent_pipeline_status", "READY")
    st.session_state.setdefault("agent_pipeline_elapsed_ms", None)
    st.session_state.setdefault("agent_pipeline_revisions", 0)
    st.session_state.setdefault("agent_trace_log", [])
    st.session_state.setdefault("agent_runs_by_msg", {})
    st.session_state.setdefault("latest_agent_result", None)


def configure_page() -> None:
    st.set_page_config(
        page_title="DocMind Studio — RAG & Multi-Agent Workbench",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _render_html(ui_theme.STUDIO_CSS)


def reset_session_docs() -> None:
    st.session_state.pop("retriever", None)
    st.session_state.vector_store = None
    st.session_state.demo_mode = False
    st.session_state.index_stats = None
    st.session_state.doc_details = []
    st.session_state.doc_manifest = []
    st.session_state.chunk_records = []
    st.session_state.doc_filter = []
    st.session_state.indexed_chunk_config = None
    st.session_state.messages = [SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)]
    st.session_state.sources_by_msg = {}
    st.session_state.follow_ups = []
    st.session_state.active_citation = None
    st.session_state.active_query = ""
    st.session_state.agent_pipeline_state = ui_theme.default_pipeline_state()
    st.session_state.agent_pipeline_status = "READY"
    st.session_state.agent_pipeline_elapsed_ms = None
    st.session_state.agent_pipeline_revisions = 0
    st.session_state.agent_trace_log = []
    st.session_state.agent_runs_by_msg = {}
    st.session_state.latest_agent_result = None


def _apply_orchestration_result(
    result: agents.OrchestrationResult,
    append_messages: bool = True,
) -> None:
    """Populate session state from a live or replayed OrchestrationResult."""
    state = ui_theme.default_pipeline_state()
    trace_log: list[dict[str, Any]] = []
    now_ts = datetime.now().strftime("%H:%M:%S")

    for step in result.steps:
        node_id = ui_theme.AGENT_ROLE_TO_NODE.get(step.agent, "router")
        state[node_id] = {"status": step.status, "meta": step.summary}
        trace_log.append(
            {
                "agent": step.label,
                "color": agents.AGENT_COLORS.get(step.agent, "#22D3EE"),
                "time": now_ts,
                "duration_ms": step.duration_ms,
                "summary": step.summary,
            }
        )
    for h in result.handoffs:
        trace_log.append(
            {
                "agent": f"{h.from_agent} → {h.to_agent}",
                "color": agents.AGENT_COLORS.get(h.from_agent, "#818CF8"),
                "time": now_ts,
                "summary": h.summary,
            }
        )

    st.session_state.agent_pipeline_state = state
    st.session_state.agent_pipeline_status = result.review.verdict
    st.session_state.agent_pipeline_elapsed_ms = result.total_duration_ms
    st.session_state.agent_pipeline_revisions = result.revisions_used
    st.session_state.agent_trace_log = trace_log
    st.session_state.latest_agent_result = result
    st.session_state.active_query = result.question
    st.session_state.follow_ups = result.follow_ups

    if append_messages:
        st.session_state.messages.append(HumanMessage(content=result.question))
        st.session_state.messages.append(AIMessage(content=result.final_markdown))
        msg_idx = len(st.session_state.messages) - 1
        st.session_state.sources_by_msg[msg_idx] = [
            {
                "source_id": item.source_id,
                "label": item.display_label(),
                "excerpt": " ".join(item.text.split())[:340] + ("..." if len(item.text) > 340 else ""),
                "score": item.score,
                "chunk_id": item.chunk_id,
                "matched_query": item.matched_query,
            }
            for item in result.evidence
        ]
        st.session_state.agent_runs_by_msg[msg_idx] = {
            "title": result.title,
            "intent": result.intent,
            "evidence_count": len(result.evidence),
            "revisions_used": result.revisions_used,
            "total_duration_ms": result.total_duration_ms,
            "review": {
                "verdict": result.review.verdict,
                "grounding_score": result.review.grounding_score,
                "issues": result.review.issues,
            },
            "steps": [
                {
                    "agent": s.agent,
                    "label": s.label,
                    "status": s.status,
                    "duration_ms": s.duration_ms,
                    "summary": s.summary,
                }
                for s in result.steps
            ],
            "handoffs": [
                {"from_agent": h.from_agent, "to_agent": h.to_agent, "summary": h.summary}
                for h in result.handoffs
            ],
        }
        if st.session_state.sources_by_msg[msg_idx]:
            st.session_state.active_citation = st.session_state.sources_by_msg[msg_idx][0]


def launch_demo_workspace(replay_id: str = "revise_loop", animate: bool = False) -> None:
    """Activate the zero-key Demo Workspace and load a pre-recorded orchestration replay."""
    bundle = _get_demo_bundle()
    chunks = bundle["chunks"]
    docs_meta = []
    for doc in bundle["documents"]:
        doc_chunks = [c for c in chunks if c["doc_name"] == doc["name"]]
        chars = sum(len(c["text"]) for c in doc_chunks)
        docs_meta.append(
            {
                "name": doc["name"],
                "ext": doc["ext"],
                "size_kb": float(doc.get("size_kb", 0.0)),
                "pages": int(doc.get("pages", 1)),
                "chunks": len(doc_chunks),
                "chars": chars,
                "hash": doc.get("hash", ""),
            }
        )

    st.session_state.demo_mode = True
    st.session_state.studio_mode = "Multi-Agent Studio"
    st.session_state.vector_store = None
    st.session_state.doc_details = docs_meta
    st.session_state.chunk_records = chunks
    st.session_state.doc_manifest = [
        {"name": d["name"], "status": "ok", "chunks": d["chunks"], "deduped": 0}
        for d in docs_meta
    ]
    st.session_state.index_stats = {
        "files": [d["name"] for d in docs_meta],
        "pages": sum(d["pages"] for d in docs_meta),
        "chunks": len(chunks),
        "deduped": 0,
    }
    st.session_state.messages = [SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)]
    st.session_state.sources_by_msg = {}
    st.session_state.agent_runs_by_msg = {}
    st.session_state.active_citation = None

    replay_dict = next(
        (r for r in bundle["replays"] if r.get("id") == replay_id),
        bundle["replays"][0],
    )
    result = agents.orchestration_result_from_dict(replay_dict)
    if animate:
        # Step briefly through the live DAG animation before settling
        dag_slot = st.empty()
        anim_state = ui_theme.default_pipeline_state()
        for step in result.steps:
            node_id = ui_theme.AGENT_ROLE_TO_NODE.get(step.agent, "router")
            anim_state[node_id] = {"status": "running", "meta": step.summary}
            with dag_slot:
                components.html(
                    ui_theme.render_agent_dag_html(
                        anim_state,
                        "RUNNING",
                        None,
                        revisions_used=(1 if step.status == "revised" else 0),
                    ),
                    height=DAG_HEIGHT,
                    scrolling=False,
                )
            time.sleep(0.18)
            anim_state[node_id] = {"status": step.status, "meta": step.summary}
        dag_slot.empty()

    _apply_orchestration_result(result, append_messages=True)


def run_demo_replay(replay_id: str) -> None:
    """Append another pre-recorded orchestration replay while staying in Demo Mode."""
    bundle = _get_demo_bundle()
    replay_dict = next(
        (r for r in bundle["replays"] if r.get("id") == replay_id),
        bundle["replays"][0],
    )
    result = agents.orchestration_result_from_dict(replay_dict)
    _apply_orchestration_result(result, append_messages=True)


def handle_sidebar() -> tuple[str, str | None]:
    st.sidebar.markdown(ui_theme.render_sidebar_brand(), unsafe_allow_html=True)

    st.sidebar.caption("API CONNECTION")
    env_key = os.getenv("GOOGLE_API_KEY", "")
    default_key = st.session_state.get(
        "api_key", "" if env_key == PLACEHOLDER_KEY else env_key
    )
    api_key = st.sidebar.text_input(
        "Gemini API Key",
        type="password",
        placeholder="AIza...",
        help="Optional for Demo Workspace. Stored only in your current session.",
        value=default_key,
    )

    level, message = rag_utils.validate_api_key(api_key)
    if level == "ok":
        st.session_state.api_key = api_key.strip()
        st.sidebar.caption(f"● {message}")
    elif level == "warn":
        st.session_state.api_key = api_key.strip()
        st.sidebar.warning(message)
    elif level == "error":
        st.session_state.api_key = ""
        st.session_state.pop("_chat_models", None)
        st.sidebar.error(message)
    else:
        st.session_state.api_key = ""
        st.session_state.pop("_chat_models", None)
        st.sidebar.caption(message)

    selected_model = st.sidebar.selectbox(
        "Model",
        AVAILABLE_MODELS,
        index=0,
        help="Gemini model used for live synthesis (BYOK).",
    )
    st.session_state.model = selected_model

    with st.sidebar.expander("Retrieval Settings", expanded=False):
        st.session_state.search_mode = st.selectbox(
            "Search Strategy",
            ["Diverse (MMR)", "Similarity"],
            index=0 if st.session_state.search_mode == "Diverse (MMR)" else 1,
        )
        st.session_state.retriever_k = st.slider(
            "Top-K Sources", 2, 10, int(st.session_state.retriever_k)
        )
        st.session_state.mmr_lambda = st.slider(
            "Diversity (λ)", 0.2, 1.0, float(st.session_state.mmr_lambda), 0.05
        )
        st.session_state.min_score = st.slider(
            "Min Relevance", 0.0, 0.7, float(st.session_state.min_score), 0.05
        )
        st.session_state.chunk_size = st.slider(
            "Chunk Size", 500, 2000, int(st.session_state.chunk_size), 100
        )
        st.session_state.chunk_overlap = st.slider(
            "Chunk Overlap", 50, 400, int(st.session_state.chunk_overlap), 25
        )

        if st.session_state.doc_details:
            doc_names = [d["name"] for d in st.session_state.doc_details]
            st.session_state.doc_filter = st.multiselect(
                "Filter Documents",
                options=doc_names,
                default=[n for n in st.session_state.doc_filter if n in doc_names],
            )

        active_cfg = st.session_state.indexed_chunk_config
        cur_cfg = (st.session_state.chunk_size, st.session_state.chunk_overlap)
        if active_cfg and active_cfg != cur_cfg:
            st.caption("Re-index to apply chunk size/overlap changes.")

    stats = st.session_state.index_stats
    if stats:
        mode_tag = "DEMO" if st.session_state.demo_mode else "LIVE"
        st.sidebar.divider()
        st.sidebar.caption(
            f"{mode_tag} CORPUS · {len(stats['files'])} file(s) · {stats['chunks']} chunks"
        )

    st.sidebar.divider()
    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = [SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)]
            st.session_state.sources_by_msg = {}
            st.session_state.follow_ups = []
            st.session_state.active_citation = None
            st.session_state.active_query = ""
            st.session_state.agent_trace_log = []
            st.session_state.agent_runs_by_msg = {}
            st.session_state.agent_pipeline_state = ui_theme.default_pipeline_state()
            st.session_state.agent_pipeline_status = "READY"
            st.session_state.agent_pipeline_elapsed_ms = None
            st.session_state.agent_pipeline_revisions = 0
            st.session_state.latest_agent_result = None
            st.rerun()
    with col2:
        if st.button("Reset Docs", use_container_width=True):
            reset_session_docs()
            st.rerun()

    message_count = len(st.session_state.messages) - 1
    if message_count > 0:
        st.sidebar.download_button(
            "Export Chat (.md)",
            rag_utils.export_chat_markdown(
                st.session_state.messages,
                st.session_state.sources_by_msg,
                model_name=selected_model,
                index_stats=stats,
            ),
            f"docmind_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            "text/markdown",
            use_container_width=True,
        )
        st.sidebar.download_button(
            "Export Session (.json)",
            rag_utils.export_session_json(
                st.session_state.messages,
                st.session_state.sources_by_msg,
                list(st.session_state.agent_runs_by_msg.values()),
            ),
            f"docmind_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            "application/json",
            use_container_width=True,
        )
    if st.session_state.latest_agent_result is not None:
        st.sidebar.download_button(
            "Export Research Brief (.md)",
            agents.export_brief_markdown(st.session_state.latest_agent_result),
            f"docmind_brief_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            "text/markdown",
            use_container_width=True,
        )

    st.sidebar.markdown(ui_theme.render_sidebar_links(), unsafe_allow_html=True)
    return selected_model, (st.session_state.get("api_key") or None)


def index_uploaded_files(uploaded_files) -> None:
    user_api_key = st.session_state.get("api_key", "")
    if not user_api_key:
        st.error("Enter a valid Gemini API key in the sidebar before indexing.")
        return
    if not uploaded_files:
        st.error("Select at least one PDF, TXT, or MD file to index.")
        return

    chunk_size = int(st.session_state.chunk_size)
    chunk_overlap = int(st.session_state.chunk_overlap)
    all_lc_docs: list[Document] = []
    all_chunk_records: list[dict[str, Any]] = []
    doc_details: list[dict[str, Any]] = []
    doc_manifest: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    total_deduped = 0
    total_sections = 0
    temp_paths: list[str] = []

    with st.spinner("Indexing documents with rich metadata & deduplication..."):
        try:
            for uploaded_file in uploaded_files:
                file_name = uploaded_file.name
                raw_bytes = uploaded_file.getvalue()
                file_hash = rag_utils.short_hash(raw_bytes, length=12)
                file_type = rag_utils.detect_file_type(file_name)
                size_kb = len(raw_bytes) / 1024.0

                try:
                    raw_items: list[dict[str, Any]] = []
                    page_count = 0
                    if file_type == "pdf":
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(raw_bytes)
                            tmp_path = tmp.name
                        temp_paths.append(tmp_path)
                        pdf_docs = PyPDFLoader(tmp_path).load()
                        page_texts = [d.page_content or "" for d in pdf_docs]
                        cleaned_pages = rag_utils.strip_repeated_headers_footers(page_texts)
                        page_count = len(cleaned_pages)
                        for p_idx, p_text in enumerate(cleaned_pages, start=1):
                            if not p_text.strip():
                                continue
                            sec_items = rag_utils.chunk_document_text(
                                p_text, "txt", chunk_size=chunk_size, chunk_overlap=chunk_overlap
                            )
                            for item in sec_items:
                                item["page"] = p_idx
                                raw_items.append(item)
                    else:
                        decoded = rag_utils.decode_text_bytes(raw_bytes)
                        raw_items = rag_utils.chunk_document_text(
                            decoded, file_type, chunk_size=chunk_size, chunk_overlap=chunk_overlap
                        )
                        page_count = max(1, len({i.get("section") for i in raw_items if i.get("section")}) or 1)

                    records, deduped = rag_utils.enrich_chunks(
                        raw_items,
                        doc_name=file_name,
                        doc_hash=file_hash,
                        file_type=file_type,
                        seen_hashes=seen_hashes,
                    )
                    total_deduped += deduped
                    file_chars = sum(len(r.text) for r in records)
                    total_sections += page_count

                    for rec in records:
                        meta: dict[str, Any] = {
                            "chunk_id": rec.chunk_id,
                            "doc_name": rec.doc_name,
                            "doc_hash": rec.doc_hash,
                            "file_type": rec.file_type,
                            "section": rec.section,
                            "chunk_index": rec.chunk_index,
                            "total_chunks": rec.total_chunks,
                            "token_estimate": rec.token_estimate,
                        }
                        if rec.page is not None:
                            meta["page"] = rec.page
                            meta["page_indexed"] = True
                        all_lc_docs.append(Document(page_content=rec.text, metadata=meta))
                        all_chunk_records.append(
                            {
                                "chunk_id": rec.chunk_id,
                                "doc_name": rec.doc_name,
                                "doc_hash": rec.doc_hash,
                                "file_type": rec.file_type,
                                "page": rec.page,
                                "section": rec.section,
                                "chunk_index": rec.chunk_index,
                                "total_chunks": rec.total_chunks,
                                "token_estimate": rec.token_estimate,
                                "text": rec.text,
                            }
                        )

                    doc_details.append(
                        {
                            "name": file_name,
                            "ext": file_type,
                            "size_kb": size_kb,
                            "pages": page_count,
                            "chunks": len(records),
                            "chars": file_chars,
                            "hash": file_hash,
                        }
                    )
                    doc_manifest.append(
                        {"name": file_name, "status": "ok", "chunks": len(records), "deduped": deduped}
                    )
                except Exception as file_exc:
                    safe_err = rag_utils.sanitize_error_text(str(file_exc))
                    doc_manifest.append(
                        {"name": file_name, "status": "error", "error": safe_err[:160]}
                    )

            if not all_lc_docs:
                st.session_state.doc_manifest = doc_manifest
                st.error(
                    "No readable text was found in the uploaded file(s). "
                    "Use text-based PDF, Markdown, or TXT files."
                )
                return

            embeddings = GoogleGenerativeAIEmbeddings(
                model=DEFAULT_EMBEDDING_MODEL,
                google_api_key=user_api_key,
            )
            vector_store = FAISS.from_documents(all_lc_docs, embeddings)
            st.session_state.demo_mode = False
            st.session_state.vector_store = vector_store
            st.session_state["retriever"] = vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": int(st.session_state.retriever_k)},
            )
            st.session_state.doc_details = doc_details
            st.session_state.doc_manifest = doc_manifest
            st.session_state.chunk_records = all_chunk_records
            st.session_state.indexed_chunk_config = (chunk_size, chunk_overlap)
            st.session_state.index_stats = {
                "files": [d["name"] for d in doc_details],
                "pages": total_sections,
                "chunks": len(all_lc_docs),
                "deduped": total_deduped,
            }
            st.session_state.messages = [SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)]
            st.session_state.sources_by_msg = {}
            st.session_state.follow_ups = []
            st.session_state.active_citation = None
            st.session_state.agent_runs_by_msg = {}
            st.session_state.latest_agent_result = None
            st.session_state.agent_pipeline_state = ui_theme.default_pipeline_state()
            st.session_state.agent_pipeline_status = "READY"
            st.session_state.agent_pipeline_elapsed_ms = None
            st.session_state.agent_pipeline_revisions = 0
            st.rerun()
        except Exception as exc:
            safe_msg = rag_utils.classify_error_message(exc)
            _render_html(ui_theme.render_alert(f"Indexing failed: {safe_msg}", level="error"))
        finally:
            for path in temp_paths:
                if os.path.exists(path):
                    os.unlink(path)


def get_chat_model(model_name: str, api_key: str, temperature: float = 0.2):
    """Return a per-session cached ChatGoogleGenerativeAI instance (never cached globally)."""
    cache = st.session_state.setdefault("_chat_models", {})
    key_hash = rag_utils.short_hash(api_key, length=12)
    cache_key = (model_name, round(float(temperature), 2), key_hash)
    if cache_key not in cache:
        cache[cache_key] = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
            max_retries=2,
            request_timeout=45,
        )
    return cache[cache_key]


def retrieve_scored_chunks(
    query: str,
    k: int | None = None,
    use_mmr: bool | None = None,
    doc_filter: tuple[str, ...] | list[str] | None = None,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    """Retrieve normalized scored chunks from the active FAISS vector store."""
    vector_store = st.session_state.get("vector_store")
    if vector_store is None:
        return []

    target_k = int(k if k is not None else st.session_state.retriever_k)
    mmr_enabled = (
        use_mmr
        if use_mmr is not None
        else (st.session_state.search_mode == "Diverse (MMR)")
    )
    allowed_docs = set(
        doc_filter if doc_filter is not None else st.session_state.doc_filter
    )
    threshold = float(min_score if min_score is not None else st.session_state.min_score)

    fetch_k = max(24, target_k * 6) if allowed_docs else (max(12, target_k * 3) if mmr_enabled else target_k)
    raw_with_scores = vector_store.similarity_search_with_score(query, k=fetch_k)

    candidates: list[dict[str, Any]] = []
    for doc, dist in raw_with_scores:
        meta = getattr(doc, "metadata", {}) or {}
        doc_name = str(meta.get("doc_name") or meta.get("source") or "Document")
        if allowed_docs and doc_name not in allowed_docs:
            continue
        score = rag_utils.normalize_faiss_score(dist, metric="l2")
        if score < threshold:
            continue
        page_val = meta.get("page")
        page_num = (
            page_val
            if (isinstance(page_val, int) and meta.get("page_indexed"))
            else (page_val + 1 if isinstance(page_val, int) else None)
        )
        candidates.append(
            {
                "chunk_id": str(meta.get("chunk_id") or rag_utils.short_hash(doc.page_content)),
                "doc_name": doc_name,
                "page": page_num,
                "section": meta.get("section"),
                "score": round(score, 4),
                "text": doc.page_content,
                "doc": doc,
                "matched_query": query,
            }
        )

    if mmr_enabled and len(candidates) > target_k:
        try:
            mmr_kwargs: dict[str, Any] = {
                "k": target_k,
                "fetch_k": fetch_k,
                "lambda_mult": float(st.session_state.mmr_lambda),
            }
            if allowed_docs:
                mmr_kwargs["filter"] = lambda meta: (
                    str(meta.get("doc_name") or meta.get("source") or "Document") in allowed_docs
                )
            mmr_docs = vector_store.max_marginal_relevance_search(query, **mmr_kwargs)
            by_chunk_id = {c["chunk_id"]: c for c in candidates}
            ordered: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            for d in mmr_docs:
                cid = str((d.metadata or {}).get("chunk_id") or rag_utils.short_hash(d.page_content))
                if cid in by_chunk_id and cid not in seen_ids:
                    ordered.append(by_chunk_id[cid])
                    seen_ids.add(cid)
            for c in candidates:
                if len(ordered) >= target_k:
                    break
                if c["chunk_id"] not in seen_ids:
                    ordered.append(c)
                    seen_ids.add(c["chunk_id"])
            if ordered:
                candidates = ordered
        except Exception:
            pass

    selected = candidates[:target_k]
    for i, item in enumerate(selected, start=1):
        item["source_id"] = f"S{i}"
        parts = [item["doc_name"]]
        if isinstance(item["page"], int):
            parts.append(f"Page {item['page']}")
        if item.get("section"):
            parts.append(str(item["section"]))
        item["label"] = " · ".join(parts)
        item["excerpt"] = " ".join(item["text"].split())[:340] + (
            "..." if len(item["text"]) > 340 else ""
        )
    return selected


def _build_llm_callable(model_name: str, api_key: str):
    def _call(system_prompt: str, user_prompt: str, temperature: float, role_name: str) -> str:
        llm = get_chat_model(model_name, api_key, temperature=temperature)
        prompt = ChatPromptTemplate.from_messages(
            [("system", "{sys}"), ("human", "{usr}")]
        )
        chain = prompt | llm | StrOutputParser()
        return chain.invoke({"sys": system_prompt, "usr": user_prompt})

    return _call


def render_citation_inspector() -> None:
    active = st.session_state.get("active_citation")
    highlight_q = (
        (active.get("matched_query") if isinstance(active, dict) else None)
        or st.session_state.get("active_query")
        or ""
    )
    if active:
        _render_html(
            ui_theme.render_citation_card(
                label=f"[{active.get('source_id', 'S')}] {active.get('label', 'Source')}",
                excerpt=active.get("excerpt", ""),
                score=active.get("score"),
                query=highlight_q,
            )
        )
    else:
        _render_html(
            ui_theme.render_empty_state(
                "No passage selected",
                "Click any [Sx] citation chip beneath an answer to inspect the exact grounded passage with highlighted query terms.",
                badge="EVIDENCE",
            )
        )

    latest_sources = None
    for idx in sorted(st.session_state.sources_by_msg.keys(), reverse=True):
        if st.session_state.sources_by_msg[idx]:
            latest_sources = st.session_state.sources_by_msg[idx]
            break
    if latest_sources:
        st.caption(f"ACTIVE EVIDENCE PACK ({len(latest_sources)})")
        for s_idx, entry in enumerate(latest_sources[:7]):
            label = entry.get("label", "Source") if isinstance(entry, dict) else entry[0]
            sid = entry.get("source_id", f"S{s_idx+1}") if isinstance(entry, dict) else f"S{s_idx+1}"
            if st.button(f"{sid} · {label}", key=f"insp_{sid}_{s_idx}", use_container_width=True):
                if isinstance(entry, dict):
                    st.session_state.active_citation = entry
                else:
                    st.session_state.active_citation = {
                        "source_id": sid,
                        "label": entry[0],
                        "excerpt": entry[1],
                    }
                st.rerun()


def render_message_sources(msg_idx: int, snippets: list) -> None:
    if not snippets:
        return
    cols = st.columns(min(4, len(snippets)))
    for s_idx, entry in enumerate(snippets):
        col = cols[s_idx % len(cols)]
        if isinstance(entry, dict):
            sid = entry.get("source_id", f"S{s_idx+1}")
            label = entry.get("label", "Source")
            payload = entry
        else:
            sid = f"S{s_idx+1}"
            label = entry[0]
            payload = {"source_id": sid, "label": entry[0], "excerpt": entry[1]}
        short_lbl = label.split(" · ")[0]
        if len(short_lbl) > 14:
            short_lbl = short_lbl[:13] + "…"
        chip_text = f"{sid} · {short_lbl}"
        if col.button(chip_text, key=f"cite_{msg_idx}_{s_idx}", use_container_width=True, help=label):
            st.session_state.active_citation = payload
            st.rerun()


def display_chat_messages(show_agent_meta: bool = False) -> None:
    for idx, message in enumerate(st.session_state.messages[1:], start=1):
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                run_meta = st.session_state.agent_runs_by_msg.get(idx)
                if run_meta and show_agent_meta:
                    _render_html(
                        ui_theme.render_verdict_bar(
                            verdict=run_meta["review"]["verdict"],
                            grounding_score=run_meta["review"]["grounding_score"],
                            evidence_count=run_meta["evidence_count"],
                            revisions=run_meta["revisions_used"],
                            total_ms=run_meta["total_duration_ms"],
                        )
                    )
                snippets = st.session_state.sources_by_msg.get(idx)
                if snippets:
                    valid_ids = {
                        (entry.get("source_id") if isinstance(entry, dict) else f"S{s_idx + 1}")
                        for s_idx, entry in enumerate(snippets)
                    }
                    linked_content, _ = rag_utils.linkify_inline_citations(
                        message.content, idx, valid_ids
                    )
                    st.markdown(linked_content, unsafe_allow_html=True)
                    render_message_sources(idx, snippets)
                    anchors = "".join(
                        f'<span id="dm-src-{idx}-{entry.get("source_id") if isinstance(entry, dict) else f"S{s_idx + 1}"}"></span>'
                        for s_idx, entry in enumerate(snippets)
                    )
                    _render_html(anchors)
                else:
                    st.markdown(message.content)
                if run_meta:
                    with st.expander(f"Agent Trace & Handoffs ({len(run_meta['steps'])} steps)"):
                        st.markdown(rag_utils.format_agent_trace_markdown(run_meta["steps"]))
                        if run_meta.get("handoffs"):
                            st.caption("Handoffs")
                            for h in run_meta["handoffs"]:
                                st.caption(f"`{h['from_agent']}` → `{h['to_agent']}` · {h['summary']}")


def run_quick_qa_turn(prompt: str, model_name: str, api_key: str) -> None:
    st.session_state.messages.append(HumanMessage(content=prompt))
    st.session_state.active_query = prompt
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            try:
                retrieval_query = rag_utils.build_contextual_query(
                    prompt, st.session_state.messages[:-1]
                )
                scored_chunks = retrieve_scored_chunks(retrieval_query)
                if not scored_chunks:
                    no_ctx = (
                        "I could not find relevant passages meeting the minimum relevance threshold. "
                        "Try lowering 'Min Relevance' in Retrieval Settings or rephrasing your question."
                    )
                    _render_html(ui_theme.render_alert(no_ctx, level="warn"))
                    st.session_state.messages.append(AIMessage(content=no_ctx))
                    st.rerun()
                    return

                context = rag_utils.format_numbered_context(scored_chunks)
                chat_model = get_chat_model(model_name, api_key, temperature=0.2)
                chat_prompt = ChatPromptTemplate.from_messages(
                    [
                        ("system", DEFAULT_SYSTEM_MESSAGE),
                        MessagesPlaceholder("history"),
                        ("human", "Context:\n{context}\n\nQuestion: {question}"),
                    ]
                )
                chain = chat_prompt | chat_model | StrOutputParser()
                history_window = list(st.session_state.messages[1:-1][-6:])

                placeholder = st.empty()
                raw_response = ""
                for chunk in chain.stream(
                    {"history": history_window, "context": context, "question": prompt}
                ):
                    if chunk:
                        raw_response += chunk
                        display_partial = raw_response.split("---FOLLOWUPS---", 1)[0]
                        placeholder.markdown(display_partial + "▌")

                clean_answer, follow_ups = rag_utils.split_answer_and_followups(raw_response)
                if clean_answer.strip():
                    placeholder.markdown(clean_answer)
                    st.session_state.messages.append(AIMessage(content=clean_answer))
                    msg_index = len(st.session_state.messages) - 1
                    st.session_state.sources_by_msg[msg_index] = [
                        {
                            "source_id": c["source_id"],
                            "label": c["label"],
                            "excerpt": c["excerpt"],
                            "score": c["score"],
                            "chunk_id": c["chunk_id"],
                            "matched_query": prompt,
                        }
                        for c in scored_chunks
                    ]
                    st.session_state.follow_ups = follow_ups
                    st.session_state.active_citation = st.session_state.sources_by_msg[msg_index][0]
                else:
                    empty_msg = "No response received from the model. Try again or switch models."
                    placeholder.error(empty_msg)
                    st.session_state.messages.append(AIMessage(content=empty_msg))

                st.rerun()
            except Exception as exc:
                err_msg = rag_utils.classify_error_message(exc)
                _render_html(ui_theme.render_alert(err_msg, level="error"))
                st.session_state.messages.append(AIMessage(content=err_msg))


def run_multi_agent_turn(
    prompt: str,
    model_name: str,
    api_key: str,
    dag_slot,
) -> None:
    st.session_state.messages.append(HumanMessage(content=prompt))
    st.session_state.active_query = prompt
    st.session_state.agent_pipeline_state = ui_theme.default_pipeline_state()
    st.session_state.agent_pipeline_status = "RUNNING"
    st.session_state.agent_pipeline_elapsed_ms = None
    st.session_state.agent_pipeline_revisions = 0
    st.session_state.agent_trace_log = []

    def _refresh_dag(status: str, elapsed: int | None = None, revs: int = 0) -> None:
        with dag_slot:
            components.html(
                ui_theme.render_agent_dag_html(
                    st.session_state.agent_pipeline_state,
                    status,
                    elapsed,
                    revisions_used=revs,
                ),
                height=DAG_HEIGHT,
                scrolling=False,
            )

    _refresh_dag("RUNNING")

    def _on_event(event_type: str, payload: dict[str, Any]) -> None:
        state = st.session_state.agent_pipeline_state
        now_ts = datetime.now().strftime("%H:%M:%S")
        if event_type == "step_start":
            node_id = ui_theme.AGENT_ROLE_TO_NODE.get(payload["agent"], "router")
            state[node_id] = {"status": "running", "meta": payload.get("meta", "Working...")}
            _refresh_dag("RUNNING")
        elif event_type == "step_done":
            step = payload["step"]
            node_id = ui_theme.AGENT_ROLE_TO_NODE.get(step.agent, "router")
            state[node_id] = {"status": step.status, "meta": step.summary}
            st.session_state.agent_trace_log.append(
                {
                    "agent": step.label,
                    "color": agents.AGENT_COLORS.get(step.agent, "#22D3EE"),
                    "time": now_ts,
                    "duration_ms": step.duration_ms,
                    "summary": step.summary,
                }
            )
            _refresh_dag("RUNNING")
        elif event_type == "handoff":
            h = payload["handoff"]
            st.session_state.agent_trace_log.append(
                {
                    "agent": f"{h.from_agent} → {h.to_agent}",
                    "color": agents.AGENT_COLORS.get(h.from_agent, "#818CF8"),
                    "time": now_ts,
                    "summary": h.summary,
                }
            )

    cfg = agents.OrchestrationConfig(
        k_per_query=int(st.session_state.retriever_k),
        min_score=float(st.session_state.min_score),
        use_mmr=(st.session_state.search_mode == "Diverse (MMR)"),
        doc_filter=tuple(st.session_state.doc_filter),
    )

    try:
        result = agents.run_agent_team(
            question=prompt,
            retrieve_fn=lambda q, k, use_mmr, doc_filter: retrieve_scored_chunks(
                q, k=k, use_mmr=use_mmr, doc_filter=doc_filter, min_score=cfg.min_score
            ),
            llm_fn=_build_llm_callable(model_name, api_key),
            config=cfg,
            on_event=_on_event,
        )
        _apply_orchestration_result(result, append_messages=False)
        st.session_state.messages.append(AIMessage(content=result.final_markdown))
        msg_idx = len(st.session_state.messages) - 1
        st.session_state.sources_by_msg[msg_idx] = [
            {
                "source_id": item.source_id,
                "label": item.display_label(),
                "excerpt": " ".join(item.text.split())[:340] + ("..." if len(item.text) > 340 else ""),
                "score": item.score,
                "chunk_id": item.chunk_id,
                "matched_query": item.matched_query,
            }
            for item in result.evidence
        ]
        st.session_state.agent_runs_by_msg[msg_idx] = {
            "title": result.title,
            "intent": result.intent,
            "evidence_count": len(result.evidence),
            "revisions_used": result.revisions_used,
            "total_duration_ms": result.total_duration_ms,
            "review": {
                "verdict": result.review.verdict,
                "grounding_score": result.review.grounding_score,
                "issues": result.review.issues,
            },
            "steps": [
                {
                    "agent": s.agent,
                    "label": s.label,
                    "status": s.status,
                    "duration_ms": s.duration_ms,
                    "summary": s.summary,
                }
                for s in result.steps
            ],
            "handoffs": [
                {"from_agent": h.from_agent, "to_agent": h.to_agent, "summary": h.summary}
                for h in result.handoffs
            ],
        }
        if st.session_state.sources_by_msg[msg_idx]:
            st.session_state.active_citation = st.session_state.sources_by_msg[msg_idx][0]
        st.rerun()
    except Exception as exc:
        err_msg = rag_utils.classify_error_message(exc)
        st.session_state.agent_pipeline_status = "ERROR"
        _refresh_dag("ERROR")
        _render_html(ui_theme.render_alert(err_msg, level="error"))
        st.session_state.messages.append(AIMessage(content=err_msg))


def render_knowledge_base_tab() -> None:
    doc_details = st.session_state.doc_details
    if not doc_details:
        _render_html(
            ui_theme.render_empty_state(
                "Your Knowledge Base is empty",
                "Launch the zero-key Demo Workspace to inspect pre-indexed chunks, token distributions, and analytics—or upload PDF, Markdown, and TXT files from the Command Bar above.",
                badge="KNOWLEDGE BASE",
            )
        )
        b_col1, b_col2, b_col3 = st.columns([1.2, 1.4, 1.2])
        with b_col2:
            if st.button("Launch Demo Workspace", type="primary", key="kb_launch_demo", use_container_width=True):
                launch_demo_workspace("revise_loop", animate=False)
                st.rerun()
        return

    summary = rag_utils.build_corpus_summary(doc_details)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        exts = " · ".join(f"{k.upper()}: {v}" for k, v in summary["ext_counts"].items())
        _render_html(ui_theme.render_metric_card("Corpus Size", f"{summary['total_files']} files", exts))
    with c2:
        _render_html(
            ui_theme.render_metric_card(
                "Indexed Chunks",
                f"{summary['total_chunks']:,}",
                f"Avg {summary['avg_chars_per_chunk']} chars/chunk",
            )
        )
    with c3:
        _render_html(
            ui_theme.render_metric_card(
                "Context Footprint",
                f"~{summary['total_tokens']:,}",
                "Estimated tokens across index",
            )
        )
    with c4:
        overlap_pct = int(round((st.session_state.chunk_overlap / max(1, st.session_state.chunk_size)) * 100))
        _render_html(
            ui_theme.render_metric_card(
                "Retrieval Setup",
                f"Top-{st.session_state.retriever_k}",
                f"{st.session_state.search_mode} · {overlap_pct}% overlap",
            )
        )

    manifest_errors = [m for m in st.session_state.doc_manifest if m.get("status") == "error"]
    for err in manifest_errors:
        _render_html(ui_theme.render_alert(f"Skipped {err['name']}: {err['error']}", level="error"))

    st.caption("DOCUMENT CARDS")
    cols = st.columns(min(3, len(doc_details)))
    for i, doc in enumerate(doc_details):
        with cols[i % len(cols)]:
            _render_html(ui_theme.render_doc_card(doc, summary["total_chunks"]))

    chart_left, chart_right = st.columns(2, gap="medium")
    with chart_left:
        st.caption("CHUNKS PER DOCUMENT")
        df = pd.DataFrame(
            [
                {"Document": d["name"], "Chunks": d["chunks"], "Type": d["ext"].upper()}
                for d in doc_details
            ]
        )
        chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusEnd=6)
            .encode(
                x=alt.X("Chunks:Q", title="Indexed Chunks"),
                y=alt.Y("Document:N", sort="-x", title=None),
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(
                        domain=["PDF", "MD", "TXT"],
                        range=["#22D3EE", "#A78BFA", "#34D399"],
                    ),
                    legend=None,
                ),
                tooltip=["Document", "Type", "Chunks"],
            )
            .properties(height=max(160, len(df) * 44))
            .configure(background="transparent")
            .configure_axis(
                labelColor="#B4C0D2",
                titleColor="#8899AE",
                gridColor="rgba(148,163,184,0.12)",
                domainColor="rgba(148,163,184,0.22)",
            )
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart, use_container_width=True)

    chunks = st.session_state.get("chunk_records") or []
    with chart_right:
        st.caption("TOKEN DISTRIBUTION ACROSS CHUNKS")
        if chunks:
            tok_df = pd.DataFrame(
                [
                    {
                        "Chunk": c.get("chunk_id", ""),
                        "Tokens": int(c.get("token_estimate") or rag_utils.estimate_tokens(c.get("text", ""))),
                        "Type": str(c.get("file_type", "txt")).upper(),
                    }
                    for c in chunks
                ]
            )
            tok_chart = (
                alt.Chart(tok_df)
                .mark_bar(cornerRadiusEnd=4, opacity=0.9)
                .encode(
                    x=alt.X("Chunk:N", title="Chunk ID", axis=alt.Axis(labels=False, ticks=False)),
                    y=alt.Y("Tokens:Q", title="Est. Tokens"),
                    color=alt.Color(
                        "Type:N",
                        scale=alt.Scale(
                            domain=["PDF", "MD", "TXT"],
                            range=["#22D3EE", "#A78BFA", "#34D399"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Chunk", "Type", "Tokens"],
                )
                .properties(height=max(160, len(df) * 44))
                .configure(background="transparent")
                .configure_axis(
                    labelColor="#B4C0D2",
                    titleColor="#8899AE",
                    gridColor="rgba(148,163,184,0.12)",
                    domainColor="rgba(148,163,184,0.22)",
                )
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(tok_chart, use_container_width=True)

    # Interactive Chunk Explorer
    st.divider()
    st.caption("CHUNK EXPLORER")
    f1, f2, f3 = st.columns([2.2, 1.3, 0.9])
    with f1:
        chunk_query = st.text_input(
            "Search chunks",
            placeholder="Filter by keyword, section breadcrumb, or chunk ID...",
            label_visibility="collapsed",
        )
    with f2:
        doc_opts = ["All documents"] + [d["name"] for d in doc_details]
        selected_doc = st.selectbox("Filter document", doc_opts, label_visibility="collapsed")
    with f3:
        ext_opts = ["All", "pdf", "md", "txt"]
        selected_ext = st.selectbox("Filter type", ext_opts, label_visibility="collapsed")

    filtered_rows = rag_utils.chunk_preview_rows(
        chunks,
        search_query=chunk_query,
        doc_name=selected_doc,
        file_type=selected_ext,
        max_rows=60,
    )
    st.caption(f"Showing {len(filtered_rows)} of {len(chunks)} indexed chunk(s)")
    if not filtered_rows:
        _render_html(
            ui_theme.render_empty_state(
                "No matching chunks",
                "Try clearing your search term or selecting a different document filter.",
                badge="FILTERED",
            )
        )
    else:
        for row in filtered_rows[:24]:
            _render_html(ui_theme.render_chunk_card(row, highlight_query=chunk_query))


def main() -> None:
    init_session_state()
    configure_page()
    selected_model, user_api_key = handle_sidebar()

    stats = st.session_state.index_stats
    demo_mode = bool(st.session_state.demo_mode)
    _render_html(
        ui_theme.render_header(
            indexed=bool(stats),
            file_count=len(stats["files"]) if stats else 0,
            demo_mode=demo_mode,
        )
    )

    # Top Command Bar (compact popover upload, mode switch, instant demo controls)
    cmd_mode, cmd_upload, cmd_demo, cmd_meta = st.columns([1.65, 1.05, 1.05, 1.25], vertical_alignment="center")
    with cmd_mode:
        if hasattr(st, "segmented_control"):
            mode = st.segmented_control(
                "Workspace Mode",
                ["Multi-Agent Studio", "Quick Q&A"],
                default=st.session_state.studio_mode,
                label_visibility="collapsed",
            )
        else:
            mode = st.radio(
                "Workspace Mode",
                ["Multi-Agent Studio", "Quick Q&A"],
                index=0 if st.session_state.studio_mode == "Multi-Agent Studio" else 1,
                horizontal=True,
                label_visibility="collapsed",
            )
        if mode:
            st.session_state.studio_mode = mode
    with cmd_upload:
        upload_label = f"Corpus ({len(stats['files'])})" if stats else "Upload Docs"
        container_ctx = (
            st.popover(upload_label, use_container_width=True)
            if hasattr(st, "popover")
            else st.expander(upload_label, expanded=False)
        )
        with container_ctx:
            uploaded_files = st.file_uploader(
                "Upload PDF, Markdown, or text files",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                key="popover_uploader",
            )
            if not user_api_key:
                st.caption("Add a Gemini API key in the sidebar to index your own files.")
            if st.button(
                "Index Documents",
                type="primary",
                disabled=(not uploaded_files or not user_api_key),
                use_container_width=True,
            ):
                index_uploaded_files(uploaded_files)
    with cmd_demo:
        if demo_mode:
            if st.button("Replay Loop", key="cmd_replay_btn", use_container_width=True):
                launch_demo_workspace("revise_loop", animate=True)
                st.rerun()
        else:
            if st.button("Launch Demo", type="primary", key="cmd_demo_btn", use_container_width=True):
                launch_demo_workspace("revise_loop", animate=True)
                st.rerun()
    with cmd_meta:
        model_badge = "DEMO REPLAY" if demo_mode else f"BYOK · {html.escape(str(selected_model))}"
        _render_html(
            f'<div style="text-align:right;font-family:var(--dm-font-mono);font-size:0.68rem;'
            f'color:var(--dm-text-muted);padding:6px 4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">'
            f'{model_badge}</div>'
        )

    is_agent_mode = st.session_state.studio_mode == "Multi-Agent Studio"

    # Surface zero-key Demo Hero above the fold when no corpus is loaded yet
    if not stats:
        hero_left, hero_right = st.columns([2.2, 1.0], gap="medium", vertical_alignment="center")
        with hero_left:
            _render_html(ui_theme.render_demo_hero())
        with hero_right:
            if st.button("Launch Demo Workspace", type="primary", key="hero_launch_demo", use_container_width=True):
                launch_demo_workspace("revise_loop", animate=True)
                st.rerun()
            if st.button("Preview Clean PASS Run", key="hero_pass_demo", use_container_width=True):
                launch_demo_workspace("fastapi_pass", animate=False)
                st.rerun()
    else:
        _render_html(
            ui_theme.render_kpi_strip(
                files=len(stats["files"]),
                sections=stats["pages"],
                chunks=stats["chunks"],
                top_k=int(st.session_state.retriever_k),
            )
        )

    tab_workspace, tab_kb = st.tabs(["Workspace", "Knowledge Base"])

    with tab_kb:
        render_knowledge_base_tab()

    pipeline_slot = None
    with tab_workspace:
        manifest_errors = [m for m in st.session_state.doc_manifest if m.get("status") == "error"]
        for err in manifest_errors:
            _render_html(
                ui_theme.render_alert(
                    f"Skipped {err['name']}: {err.get('error', 'unreadable file')}",
                    level="error",
                )
            )

        if is_agent_mode:
            pipeline_slot = st.empty()
            with pipeline_slot:
                components.html(
                    ui_theme.render_agent_dag_html(
                        st.session_state.agent_pipeline_state,
                        st.session_state.agent_pipeline_status,
                        st.session_state.agent_pipeline_elapsed_ms,
                        revisions_used=int(st.session_state.agent_pipeline_revisions),
                    ),
                    height=DAG_HEIGHT,
                    scrolling=False,
                )

        # Split-Pane Studio: Synthesis Stream (left) | Tabbed Live Inspector (right)
        chat_col, side_col = st.columns([1.85, 1.15] if is_agent_mode else [2.1, 1.05], gap="medium")

        with side_col:
            insp_evidence, insp_trace = st.tabs(["Evidence", "Trace & Handoffs"])
            with insp_evidence:
                render_citation_inspector()
            with insp_trace:
                _render_html(ui_theme.render_activity_feed(st.session_state.agent_trace_log))

        with chat_col:
            display_chat_messages(show_agent_meta=is_agent_mode)

            if not stats:
                c1, c2, c3 = st.columns(3)
                with c1:
                    _render_html(ui_theme.render_metric_card("Vector Search", "FAISS + MMR", "Diverse relevance ranking"))
                with c2:
                    _render_html(ui_theme.render_metric_card("Citations", "Grounded [Sx]", "Click chips to highlight text"))
                with c3:
                    _render_html(ui_theme.render_metric_card("Agent Studio", "5-Node DAG", "Router → Verify → Synthesize"))

            triggered_prompt = None
            if demo_mode:
                bundle = _get_demo_bundle()
                st.caption("DEMO REPLAYS (ZERO API KEY)")
                r_cols = st.columns(len(bundle["replays"]))
                for r_idx, replay in enumerate(bundle["replays"]):
                    if r_cols[r_idx].button(
                        replay["label"],
                        key=f"demo_replay_{replay['id']}_{len(st.session_state.messages)}",
                        use_container_width=True,
                    ):
                        run_demo_replay(replay["id"])
                        st.rerun()

            if stats and not demo_mode and len(st.session_state.messages) == 1 and user_api_key:
                st.caption("Smart starter prompts")
                p_cols = st.columns(2)
                for idx, starter in enumerate(STARTER_PROMPTS):
                    if p_cols[idx % 2].button(starter, key=f"starter_{idx}", use_container_width=True):
                        triggered_prompt = starter

            if st.session_state.follow_ups and not demo_mode and len(st.session_state.messages) > 1 and user_api_key:
                st.caption("Follow-up questions")
                f_cols = st.columns(len(st.session_state.follow_ups))
                for f_idx, fup in enumerate(st.session_state.follow_ups):
                    if f_cols[f_idx].button(
                        fup,
                        key=f"fup_{len(st.session_state.messages)}_{f_idx}",
                        use_container_width=True,
                    ):
                        triggered_prompt = fup

            if triggered_prompt and user_api_key and stats and not demo_mode:
                if is_agent_mode and pipeline_slot is not None:
                    run_multi_agent_turn(triggered_prompt, selected_model, user_api_key, pipeline_slot)
                else:
                    run_quick_qa_turn(triggered_prompt, selected_model, user_api_key)

    # Bottom-pinned composer at ROOT level (fixes mid-page floating st.chat_input!)
    can_chat_live = bool(user_api_key and stats and not demo_mode)
    if demo_mode and not user_api_key:
        composer_placeholder = "Demo mode active — add a Gemini API key in the sidebar & upload docs to ask live questions"
    elif is_agent_mode:
        composer_placeholder = "Run multi-agent analysis over your documents..."
    else:
        composer_placeholder = "Ask your documents anything..."

    user_prompt = st.chat_input(
        composer_placeholder,
        disabled=not can_chat_live,
    )
    if user_prompt and user_prompt.strip() and can_chat_live:
        if is_agent_mode and pipeline_slot is not None:
            run_multi_agent_turn(user_prompt.strip(), selected_model, user_api_key, pipeline_slot)
        else:
            run_quick_qa_turn(user_prompt.strip(), selected_model, user_api_key)


if __name__ == "__main__":
    main()
