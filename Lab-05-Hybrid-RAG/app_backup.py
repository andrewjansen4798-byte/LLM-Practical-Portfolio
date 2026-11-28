from __future__ import annotations

import hashlib
import logging
import tempfile
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    chroma_folder: str = "chroma_db"
    collection_name: str = "university_documents"
    embedding_model: str = "qwen3-embedding:0.6b"
    llm_model: str = "llama3.2"
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4
    history_messages: int = 6
    num_ctx: int = 8192  # Ollama's default (2048) is too small for summaries
    summary_batch_chars: int = 6000


CONFIG = Config()

NOT_FOUND_MESSAGE = "I could not find this information in the available documents."

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful University Knowledge Assistant.\n"
        "Answer the user's question using ONLY the provided document context.\n"
        "Rules:\n"
        "1. Do not invent facts or use outside knowledge.\n"
        f'2. If the answer is not in the context, reply exactly: "{NOT_FOUND_MESSAGE}"\n'
        "3. Be clear and concise.",
    ),
    (
        "human",
        "Previous conversation:\n{history}\n\n"
        "Document context:\n{context}\n\n"
        "Question: {question}",
    ),
])

CONDENSE_PROMPT = ChatPromptTemplate.from_template(
    "Given the conversation below and a follow-up question, rewrite the "
    "follow-up as a standalone question. Return ONLY the rewritten question.\n\n"
    "Conversation:\n{history}\n\nFollow-up question: {question}\n\n"
    "Standalone question:"
)

SUMMARY_MAP_PROMPT = ChatPromptTemplate.from_template(
    "Below is an excerpt from a university document. Write concise notes "
    "capturing its key facts, requirements, dates, figures and names. "
    "Use ONLY the text provided.\n\nExcerpt:\n{text}\n\nNotes:"
)

SUMMARY_FINAL_PROMPT = ChatPromptTemplate.from_template(
    "Using ONLY the notes below, write a summary of the document in Markdown "
    "with these sections:\n"
    "**Overview** (2-3 sentences)\n"
    "**Key points** (bullet list)\n"
    "**Important dates, numbers and requirements** (bullet list; omit if none)\n\n"
    "Notes:\n{text}\n\nSummary:"
)


# ---------------------------------------------------------------------------
# Model and vector store setup
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading models and vector database...")
def load_components() -> tuple[Chroma, ChatOllama]:
    """Create the vector store and LLM once per server session."""
    embeddings = OllamaEmbeddings(model=CONFIG.embedding_model)
    vectorstore = Chroma(
        collection_name=CONFIG.collection_name,
        persist_directory=CONFIG.chroma_folder,
        embedding_function=embeddings,
    )
    llm = ChatOllama(model=CONFIG.llm_model, temperature=0, num_ctx=CONFIG.num_ctx)
    return vectorstore, llm


# ---------------------------------------------------------------------------
# Document ingestion
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IngestResult:
    ok: bool
    message: str


def ingest_pdf(vectorstore: Chroma, file_name: str, file_bytes: bytes) -> IngestResult:
    """Chunk a PDF and store it in the vector database (skipping duplicates)."""
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    if vectorstore.get(where={"file_hash": file_hash}, limit=1)["ids"]:
        return IngestResult(False, "This PDF has already been uploaded.")

    # PyPDFLoader needs a real path, so write to a temporary file.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        pages = [d for d in PyPDFLoader(str(tmp_path)).load() if d.page_content.strip()]
        if not pages:
            return IngestResult(
                False, "No readable text found (scanned PDFs need OCR first)."
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CONFIG.chunk_size,
            chunk_overlap=CONFIG.chunk_overlap,
            add_start_index=True,  # lets us restore reading order for summaries
        )
        chunks = splitter.split_documents(pages)

        for chunk in chunks:
            chunk.metadata["source"] = file_name
            chunk.metadata["file_hash"] = file_hash

        # Deterministic IDs make re-ingestion idempotent.
        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{file_hash}_{i}"))
            for i in range(len(chunks))
        ]
        vectorstore.add_documents(documents=chunks, ids=ids)
        return IngestResult(True, f"Processed {len(chunks)} text chunks.")
    finally:
        tmp_path.unlink(missing_ok=True)


def list_documents(vectorstore: Chroma) -> list[dict]:
    """Return one entry per uploaded PDF with its name and chunk count."""
    metadatas = vectorstore.get(include=["metadatas"])["metadatas"] or []
    grouped: dict[str, dict] = defaultdict(lambda: {"name": "Unknown", "chunks": 0})
    for meta in metadatas:
        entry = grouped[meta.get("file_hash", "unknown")]
        entry["name"] = meta.get("source", "Unknown")
        entry["chunks"] += 1
    return [{"hash": h, **info} for h, info in grouped.items()]


def delete_document(vectorstore: Chroma, file_hash: str) -> None:
    ids = vectorstore.get(where={"file_hash": file_hash})["ids"]
    if ids:
        vectorstore.delete(ids=ids)


# ---------------------------------------------------------------------------
# Document summarisation
# ---------------------------------------------------------------------------

def load_document_chunks(vectorstore: Chroma, file_hash: str) -> list[str]:
    """Return a document's stored chunks in reading order."""
    data = vectorstore.get(where={"file_hash": file_hash}, include=["documents", "metadatas"])
    pairs = sorted(
        zip(data["documents"], data["metadatas"]),
        key=lambda p: (p[1].get("page", 0), p[1].get("start_index", 0)),
    )
    return [text for text, _ in pairs]


def batch_texts(texts: list[str], max_chars: int) -> list[str]:
    """Group texts into blocks of roughly max_chars so each fits the model's context."""
    batches: list[str] = []
    current: list[str] = []
    size = 0
    for text in texts:
        if current and size + len(text) > max_chars:
            batches.append("\n\n".join(current))
            current, size = [], 0
        current.append(text)
        size += len(text)
    if current:
        batches.append("\n\n".join(current))
    return batches


def summarize_document(
    vectorstore: Chroma,
    llm: ChatOllama,
    file_hash: str,
    on_progress: Callable[[float, str], None] | None = None,
) -> str:
    """Summarise a stored document with a map-reduce strategy.

    Each batch of chunks is condensed into notes (map). If the notes are still
    too long they are condensed again, then a final pass writes the summary.
    """
    report = on_progress or (lambda fraction, message: None)
    texts = load_document_chunks(vectorstore, file_hash)
    if not texts:
        raise ValueError("No stored content found for this document.")

    notes_chain = SUMMARY_MAP_PROMPT | llm | StrOutputParser()
    limit = CONFIG.summary_batch_chars

    batches = batch_texts(texts, limit)
    notes: list[str] = []
    for i, batch in enumerate(batches, start=1):
        report(0.9 * (i - 1) / len(batches), f"Reading section {i} of {len(batches)}...")
        notes.append(notes_chain.invoke({"text": batch}))

    # Condense further while the combined notes would overflow the context window.
    while sum(map(len, notes)) > limit:
        grouped = batch_texts(notes, limit)
        if len(grouped) >= len(notes):
            break  # nothing left to merge
        report(0.9, "Condensing notes...")
        notes = [notes_chain.invoke({"text": g}) for g in grouped]

    report(0.95, "Writing final summary...")
    final_chain = SUMMARY_FINAL_PROMPT | llm | StrOutputParser()
    return final_chain.invoke({"text": "\n\n".join(notes)}).strip()


# ---------------------------------------------------------------------------
# Retrieval and generation
# ---------------------------------------------------------------------------

def format_history(messages: list[dict]) -> str:
    recent = messages[-CONFIG.history_messages:]
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in recent) or "None"


def source_label(doc: Document, separator: str = ", ") -> str:
    source = doc.metadata.get("source", "Unknown document")
    page = doc.metadata.get("page")
    return f"{source}{separator}Page {page + 1}" if page is not None else source


def condense_question(llm: ChatOllama, question: str, history: list[dict]) -> str:
    """Rewrite follow-ups ("what about its deadline?") into standalone queries."""
    if not history:
        return question
    chain = CONDENSE_PROMPT | llm | StrOutputParser()
    rewritten = chain.invoke({"history": format_history(history), "question": question})
    return rewritten.strip() or question


def build_context(docs: list[Document]) -> str:
    return "\n\n".join(f"Source: {source_label(d)}\n{d.page_content}" for d in docs)


def unique_sources(docs: list[Document]) -> list[str]:
    return list(dict.fromkeys(source_label(d, " - ") for d in docs))


def stream_answer(
    llm: ChatOllama, question: str, docs: list[Document], history: list[dict]
) -> Iterator[str]:
    chain = ANSWER_PROMPT | llm | StrOutputParser()
    yield from chain.stream({
        "history": format_history(history),
        "context": build_context(docs),
        "question": question,
    })


# ---------------------------------------------------------------------------
# UI components
# ---------------------------------------------------------------------------

def render_sources(sources: list[str]) -> None:
    if sources:
        with st.expander("View retrieved sources"):
            for source in sources:
                st.write(f"📄 {source}")


@st.dialog("Document summary", width="large")
def show_summary_dialog(vectorstore: Chroma, llm: ChatOllama, doc: dict) -> None:
    """Show (and generate on first open) the summary of one document."""
    st.subheader(doc["name"])
    cache: dict[str, str] = st.session_state.summaries

    if doc["hash"] not in cache:
        progress = st.progress(0.0, text="Starting...")
        try:
            cache[doc["hash"]] = summarize_document(
                vectorstore,
                llm,
                doc["hash"],
                on_progress=lambda fraction, msg: progress.progress(fraction, text=msg),
            )
        except Exception:
            logger.exception("Summarisation failed for %s", doc["name"])
            progress.empty()
            st.error("Could not generate the summary. Please check that Ollama is running.")
            return
        progress.empty()

    st.markdown(cache[doc["hash"]])


def render_sidebar(vectorstore: Chroma, llm: ChatOllama) -> None:
    with st.sidebar:
        st.header("📄 Document Management")

        uploaded_files = st.file_uploader(
            "Upload PDF documents", type=["pdf"], accept_multiple_files=True
        )

        if st.button("Upload and Process PDFs", use_container_width=True):
            if not uploaded_files:
                st.warning("Please select at least one PDF.")
            for uploaded in uploaded_files or []:
                with st.spinner(f"Processing {uploaded.name}..."):
                    try:
                        result = ingest_pdf(vectorstore, uploaded.name, uploaded.getvalue())
                    except Exception:
                        logger.exception("Failed to ingest %s", uploaded.name)
                        st.error(f"{uploaded.name}: processing failed. Is Ollama running?")
                        continue
                (st.success if result.ok else st.info)(f"{uploaded.name}: {result.message}")

        st.divider()
        st.subheader("Knowledge base")
        documents = list_documents(vectorstore)
        if not documents:
            st.caption("No documents uploaded yet.")
        for doc in documents:
            name_col, summary_col, delete_col = st.columns([4, 1, 1])
            name_col.caption(f"{doc['name']} ({doc['chunks']} chunks)")
            if summary_col.button("📝", key=f"sum_{doc['hash']}", help="Summarize document"):
                show_summary_dialog(vectorstore, llm, doc)
            if delete_col.button("🗑", key=f"del_{doc['hash']}", help="Remove document"):
                delete_document(vectorstore, doc["hash"])
                st.session_state.summaries.pop(doc["hash"], None)
                st.rerun()

        st.divider()
        if st.button("Clear Chat", use_container_width=True, disabled=not st.session_state.messages):
            st.session_state.messages = []
            st.rerun()

        st.caption(
            f"LLM: {CONFIG.llm_model} · Embeddings: {CONFIG.embedding_model} · "
            "Vector DB: ChromaDB. All data is stored locally."
        )


def render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))


def handle_question(vectorstore: Chroma, llm: ChatOllama, question: str) -> None:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                query = condense_question(llm, question, history)
                docs = vectorstore.similarity_search(query, k=CONFIG.top_k)

            if not docs:
                answer, sources = NOT_FOUND_MESSAGE, []
                st.markdown(answer)
            else:
                answer = st.write_stream(stream_answer(llm, question, docs, history))
                sources = unique_sources(docs)
                render_sources(sources)

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception:
            logger.exception("Question answering failed")
            st.error("Something went wrong. Please check that Ollama is running and try again.")
            st.session_state.messages.pop()  # don't keep an unanswered question in history


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="University RAG Assistant", page_icon="🎓", layout="wide")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("summaries", {})

    vectorstore, llm = load_components()

    st.title("🎓 University Knowledge Assistant")
    st.write("Ask questions and get answers from your uploaded university documents.")
    st.divider()

    render_sidebar(vectorstore, llm)
    render_history()

    if question := st.chat_input("Ask a question about your documents..."):
        handle_question(vectorstore, llm, question)


main()