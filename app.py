import asyncio
from datetime import datetime
import importlib
import os
from pathlib import Path
import sys
import tempfile

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import streamlit as st

import rag_utils

rag_utils = importlib.reload(rag_utils)
AVAILABLE_MODELS = rag_utils.AVAILABLE_MODELS
DEFAULT_EMBEDDING_MODEL = rag_utils.DEFAULT_EMBEDDING_MODEL
PLACEHOLDER_KEY = rag_utils.PLACEHOLDER_KEY
build_contextual_query = rag_utils.build_contextual_query
classify_error_message = rag_utils.classify_error_message
export_chat_history = rag_utils.export_chat_history
extract_source_snippets = rag_utils.extract_source_snippets
format_docs = rag_utils.format_docs
validate_api_key = rag_utils.validate_api_key


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVER_K = 4

DEFAULT_SYSTEM_MESSAGE = (
    "You are DocMind, a precise document analysis assistant. "
    "Answer questions using only the provided document excerpts. "
    "Cite page numbers or filenames when relevant. "
    "If the answer is not present in the excerpts, state that clearly."
)

STARTER_PROMPTS = [
    "Summarize the key takeaways from the uploaded documents.",
    "Outline the main topics and structure covered.",
    "What concrete recommendations or action items are mentioned?",
]

load_dotenv()

try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)]
    if "sources_by_msg" not in st.session_state:
        st.session_state.sources_by_msg = {}
    if "index_stats" not in st.session_state:
        st.session_state.index_stats = None


def configure_page() -> None:
    st.set_page_config(
        page_title="DocMind — Document Q&A",
        layout="centered",
    )
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 780px;
            padding-top: 2.2rem;
            padding-bottom: 3rem;
        }
        .docmind-subtitle {
            color: #64748b;
            font-size: 0.98rem;
            margin-top: -0.6rem;
            margin-bottom: 1.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("DocMind")
    st.markdown(
        '<p class="docmind-subtitle">Grounded Q&A over PDF, Markdown, and text documents.</p>',
        unsafe_allow_html=True,
    )


def handle_sidebar() -> tuple[str, str | None]:
    st.sidebar.header("Settings")

    env_key = os.getenv("GOOGLE_API_KEY", "")
    default_key = st.session_state.get(
        "api_key", "" if env_key == PLACEHOLDER_KEY else env_key
    )
    api_key = st.sidebar.text_input(
        "Gemini API Key",
        type="password",
        placeholder="AIza...",
        help="Stored only in your current browser session.",
        value=default_key,
    )

    level, message = validate_api_key(api_key)
    if level == "ok":
        st.session_state.api_key = api_key
        os.environ["GOOGLE_API_KEY"] = api_key
        st.sidebar.caption(message)
    elif level == "warn":
        st.session_state.api_key = api_key
        st.sidebar.warning(message)
    elif level == "error":
        st.session_state.api_key = api_key
        st.sidebar.error(message)
    else:
        st.sidebar.caption(message)

    selected_model = st.sidebar.selectbox(
        "Model",
        AVAILABLE_MODELS,
        index=0,
        help="Gemini model used for response generation.",
    )
    st.session_state.model = selected_model

    st.sidebar.divider()
    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = [SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)]
            st.session_state.sources_by_msg = {}
            st.rerun()
    with col2:
        if st.button("Reset Docs", use_container_width=True):
            st.session_state.pop("retriever", None)
            st.session_state.index_stats = None
            st.session_state.messages = [SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)]
            st.session_state.sources_by_msg = {}
            st.rerun()

    message_count = len(st.session_state.messages) - 1
    if message_count > 0:
        st.sidebar.download_button(
            "Export Markdown",
            export_chat_history(st.session_state.messages),
            f"docmind_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            "text/markdown",
            use_container_width=True,
        )

    return selected_model, st.session_state.get("api_key")


def index_uploaded_files(uploaded_files) -> None:
    user_api_key = st.session_state.get("api_key", "")
    if not user_api_key:
        st.error("Enter a valid Gemini API key in the sidebar before indexing.")
        return
    if not uploaded_files:
        st.error("Select at least one PDF, TXT, or MD file to index.")
        return

    all_docs = []
    temp_paths: list[str] = []

    with st.spinner("Indexing documents..."):
        try:
            for uploaded_file in uploaded_files:
                suffix = f".{uploaded_file.name.split('.')[-1].lower()}"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                temp_paths.append(tmp_path)

                if suffix == ".pdf":
                    docs = PyPDFLoader(tmp_path).load()
                else:
                    docs = TextLoader(tmp_path, encoding="utf-8").load()

                for doc in docs:
                    doc.metadata["doc_name"] = uploaded_file.name
                all_docs.extend(docs)

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
            )
            chunks = splitter.split_documents(all_docs)
            if not chunks:
                st.error(
                    "No readable text was found in the uploaded file(s). "
                    "Use text-based PDF, Markdown, or TXT files."
                )
                return

            embeddings = GoogleGenerativeAIEmbeddings(model=DEFAULT_EMBEDDING_MODEL)
            vector_store = FAISS.from_documents(chunks, embeddings)
            st.session_state["retriever"] = vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": RETRIEVER_K},
            )
            st.session_state.index_stats = {
                "files": [f.name for f in uploaded_files],
                "pages": len(all_docs),
                "chunks": len(chunks),
            }
            st.session_state.messages = [SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)]
            st.session_state.sources_by_msg = {}
            st.rerun()
        except Exception as exc:
            st.error(f"Failed to index documents: {exc}")
        finally:
            for path in temp_paths:
                if os.path.exists(path):
                    os.unlink(path)


@st.cache_resource
def get_chat_model(model_name: str, api_key_keyed_for_cache: str | None):
    return ChatGoogleGenerativeAI(model=model_name, temperature=0.2)


def display_chat_messages() -> None:
    for idx, message in enumerate(st.session_state.messages[1:], start=1):
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)
                snippets = st.session_state.sources_by_msg.get(idx)
                if snippets:
                    with st.expander(f"Sources ({len(snippets)})"):
                        for label, excerpt in snippets:
                            st.markdown(f"**{label}**")
                            st.caption(excerpt)


def run_chat_turn(prompt: str, chat_model) -> None:
    retriever = st.session_state.get("retriever")
    if not retriever:
        with st.chat_message("assistant"):
            msg = "Index at least one document first to ask questions."
            st.info(msg)
            st.session_state.messages.append(AIMessage(content=msg))
        return

    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            try:
                retrieval_query = build_contextual_query(
                    prompt, st.session_state.messages[:-1]
                )
                retrieved_docs = retriever.invoke(retrieval_query)
                if not retrieved_docs:
                    no_ctx = "I could not find relevant passages in the indexed documents."
                    st.warning(no_ctx)
                    st.session_state.messages.append(AIMessage(content=no_ctx))
                    return

                context = format_docs(retrieved_docs)
                chat_prompt = ChatPromptTemplate.from_messages(
                    [
                        ("system", DEFAULT_SYSTEM_MESSAGE),
                        MessagesPlaceholder("history"),
                        (
                            "human",
                            "Context:\n{context}\n\nQuestion: {question}",
                        ),
                    ]
                )
                chain = chat_prompt | chat_model | StrOutputParser()
                history_window = [
                    m for m in st.session_state.messages[1:-1][-6:]
                ]

                placeholder = st.empty()
                full_response = ""
                for chunk in chain.stream(
                    {
                        "history": history_window,
                        "context": context,
                        "question": prompt,
                    }
                ):
                    if chunk:
                        full_response += chunk
                        placeholder.markdown(full_response + "▌")

                if full_response.strip():
                    placeholder.markdown(full_response)
                    st.session_state.messages.append(AIMessage(content=full_response))
                    msg_index = len(st.session_state.messages) - 1
                    st.session_state.sources_by_msg[msg_index] = extract_source_snippets(
                        retrieved_docs
                    )
                else:
                    empty_msg = "No response received from the model. Try again or switch models."
                    placeholder.error(empty_msg)
                    st.session_state.messages.append(AIMessage(content=empty_msg))

                st.rerun()
            except Exception as exc:
                err_msg = classify_error_message(exc)
                st.error(err_msg)
                st.session_state.messages.append(AIMessage(content=err_msg))


def main() -> None:
    init_session_state()
    configure_page()
    selected_model, user_api_key = handle_sidebar()

    with st.expander(
        "Documents",
        expanded=st.session_state.index_stats is None,
    ):
        uploaded_files = st.file_uploader(
            "Upload PDF, Markdown, or text files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if st.button("Index Documents", type="primary", disabled=not uploaded_files):
            index_uploaded_files(uploaded_files)

    stats = st.session_state.index_stats
    if stats:
        file_list = ", ".join(stats["files"])
        st.caption(
            f"Indexed {len(stats['files'])} file(s) ({file_list}) · "
            f"{stats['pages']} section(s) · {stats['chunks']} chunks"
        )

    chat_model = None
    if user_api_key:
        os.environ["GOOGLE_API_KEY"] = user_api_key
        chat_model = get_chat_model(selected_model, user_api_key)

    display_chat_messages()

    if stats and len(st.session_state.messages) == 1 and chat_model is not None:
        st.caption("Suggested questions")
        cols = st.columns(len(STARTER_PROMPTS))
        for col, starter in zip(cols, STARTER_PROMPTS):
            if col.button(starter, use_container_width=True):
                run_chat_turn(starter, chat_model)

    if prompt := st.chat_input(
        "Ask a question about your documents...",
        disabled=(chat_model is None),
    ):
        if prompt.strip():
            run_chat_turn(prompt.strip(), chat_model)


if __name__ == "__main__":
    main()
