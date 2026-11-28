from __future__ import annotations

import hashlib
import logging
import re
import tempfile
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterator

import pandas as pd
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # Enhanced mode degrades gracefully without it
    BM25Okapi = None

try:
    from sentence_transformers import CrossEncoder
except ImportError:
    CrossEncoder = None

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
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4              # passages sent to the LLM
    fetch_k: int = 20           # candidates pulled from each retriever (Enhanced)
    rerank_candidates: int = 10  # fused candidates passed to the cross-encoder
    rrf_k: int = 60             # standard RRF damping constant
    history_messages: int = 6
    num_ctx: int = 8192         # Ollama's default (2048) is too small
    summary_batch_chars: int = 6000


CONFIG = Config()

NOT_FOUND_MESSAGE = "I could not find this information in the available documents."


class RetrievalMode(str, Enum):
    BASIC = "Basic RAG"
    ENHANCED = "Enhanced RAG"


@dataclass(frozen=True)
class UISettings:
    mode: RetrievalMode
    compare: bool
    show_details: bool


ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful University Knowledge Assistant.\n"
        "Answer the user's question using ONLY the numbered document passages provided.\n"
        "Rules:\n"
        "1. Do not invent facts or use outside knowledge.\n"
        f'2. If the answer is not in the passages, reply exactly: "{NOT_FOUND_MESSAGE}"\n'
        "3. Cite the passages you used by number, for example [1] or [2].\n"
        "4. Be clear and concise.",
    ),
    (
        "human",
        "Previous conversation:\n{history}\n\n"
        "Document passages:\n{context}\n\n"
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
# Models and vector store
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading models and vector database...")
def load_components() -> tuple[Chroma, ChatOllama]:
    embeddings = OllamaEmbeddings(model=CONFIG.embedding_model)
    vectorstore = Chroma(
        collection_name=CONFIG.collection_name,
        persist_directory=CONFIG.chroma_folder,
        embedding_function=embeddings,
    )
    llm = ChatOllama(model=CONFIG.llm_model, temperature=0, num_ctx=CONFIG.num_ctx)
    return vectorstore, llm


@st.cache_resource(show_spinner="Loading reranker model (first run downloads it)...")
def load_reranker():
    if CrossEncoder is None:
        return None
    try:
        return CrossEncoder(CONFIG.reranker_model)
    except Exception:
        logger.exception("Could not load reranker %s", CONFIG.reranker_model)
        return None


# ---------------------------------------------------------------------------
# Document ingestion and management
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
            add_start_index=True,  # restores reading order for summaries
        )
        chunks = splitter.split_documents(pages)

        for chunk in chunks:
            chunk.metadata["source"] = file_name
            chunk.metadata["file_hash"] = file_hash

        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{file_hash}_{i}"))
            for i in range(len(chunks))
        ]
        vectorstore.add_documents(documents=chunks, ids=ids)
        return IngestResult(True, f"Processed {len(chunks)} text chunks.")
    finally:
        tmp_path.unlink(missing_ok=True)


def list_documents(vectorstore: Chroma) -> list[dict]:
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
# Retrieval
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    """A candidate passage plus its score at every pipeline stage."""
    doc: Document
    vector_rank: int | None = None
    vector_distance: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    selected: bool = False


@dataclass
class RetrievalResult:
    mode: RetrievalMode
    query: str
    chunks: list[RetrievedChunk]
    timings: dict[str, float]
    notes: list[str] = field(default_factory=list)

    @property
    def selected(self) -> list[RetrievedChunk]:
        return [c for c in self.chunks if c.selected]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def chunk_key(doc: Document) -> str:
    """Stable identity so the same passage from two retrievers is merged."""
    raw = f"{doc.metadata.get('source')}|{doc.metadata.get('page')}|{doc.page_content}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def source_label(doc: Document, separator: str = ", ") -> str:
    source = doc.metadata.get("source", "Unknown document")
    page = doc.metadata.get("page")
    return f"{source}{separator}Page {page + 1}" if page is not None else source


@st.cache_resource(show_spinner="Building keyword index...")
def build_bm25_index(_vectorstore: Chroma, chunk_count: int):
    """Build a BM25 index over all stored chunks; rebuilt when the chunk count changes."""
    data = _vectorstore.get(include=["documents", "metadatas"])
    docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(data["documents"], data["metadatas"])
    ]
    if not docs or BM25Okapi is None:
        return None, docs
    return BM25Okapi([tokenize(d.page_content) for d in docs]), docs


def bm25_search(vectorstore: Chroma, query: str, k: int) -> list[tuple[Document, float]]:
    chunk_count = len(vectorstore.get(include=[])["ids"])
    index, docs = build_bm25_index(vectorstore, chunk_count)
    if index is None:
        return []
    scores = index.get_scores(tokenize(query))
    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:k]
    return [(docs[i], float(scores[i])) for i in ranked if scores[i] > 0]


def retrieve_basic(vectorstore: Chroma, query: str) -> RetrievalResult:
    start = perf_counter()
    hits = vectorstore.similarity_search_with_score(query, k=CONFIG.top_k)
    chunks = [
        RetrievedChunk(doc=doc, vector_rank=rank, vector_distance=float(dist), selected=True)
        for rank, (doc, dist) in enumerate(hits, start=1)
    ]
    return RetrievalResult(
        RetrievalMode.BASIC, query, chunks, {"vector search": perf_counter() - start}
    )


def retrieve_enhanced(vectorstore: Chroma, query: str) -> RetrievalResult:
    timings: dict[str, float] = {}
    notes: list[str] = []
    candidates: dict[str, RetrievedChunk] = {}

    # 1. Dense (vector) retrieval
    start = perf_counter()
    for rank, (doc, dist) in enumerate(
        vectorstore.similarity_search_with_score(query, k=CONFIG.fetch_k), start=1
    ):
        chunk = candidates.setdefault(chunk_key(doc), RetrievedChunk(doc=doc))
        chunk.vector_rank, chunk.vector_distance = rank, float(dist)
    timings["vector search"] = perf_counter() - start

    # 2. Sparse (keyword) retrieval
    start = perf_counter()
    if BM25Okapi is None:
        notes.append("rank-bm25 is not installed, so keyword search was skipped.")
    else:
        for rank, (doc, _score) in enumerate(
            bm25_search(vectorstore, query, CONFIG.fetch_k), start=1
        ):
            chunk = candidates.setdefault(chunk_key(doc), RetrievedChunk(doc=doc))
            chunk.bm25_rank = rank
    timings["BM25"] = perf_counter() - start

    # 3. Reciprocal Rank Fusion
    for chunk in candidates.values():
        chunk.rrf_score = sum(
            1.0 / (CONFIG.rrf_k + rank)
            for rank in (chunk.vector_rank, chunk.bm25_rank)
            if rank is not None
        )
    fused = sorted(candidates.values(), key=lambda c: c.rrf_score or 0, reverse=True)
    fused = fused[: CONFIG.rerank_candidates]

    # 4. Cross-encoder reranking
    start = perf_counter()
    reranker = load_reranker() if fused else None
    if fused and reranker is None:
        notes.append("Reranker unavailable (install sentence-transformers); using RRF order.")
    elif reranker is not None:
        scores = reranker.predict([(query, c.doc.page_content) for c in fused])
        for chunk, score in zip(fused, scores):
            chunk.rerank_score = float(score)
        fused.sort(key=lambda c: c.rerank_score, reverse=True)
    timings["rerank"] = perf_counter() - start

    for chunk in fused[: CONFIG.top_k]:
        chunk.selected = True
    return RetrievalResult(RetrievalMode.ENHANCED, query, fused, timings, notes)


def retrieve(vectorstore: Chroma, mode: RetrievalMode, query: str) -> RetrievalResult:
    if mode is RetrievalMode.ENHANCED:
        return retrieve_enhanced(vectorstore, query)
    return retrieve_basic(vectorstore, query)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def format_history(messages: list[dict]) -> str:
    recent = messages[-CONFIG.history_messages:]
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in recent) or "None"


def condense_question(llm: ChatOllama, question: str, history: list[dict]) -> str:
    """Rewrite follow-ups into standalone queries so retrieval has full context."""
    if not history:
        return question
    chain = CONDENSE_PROMPT | llm | StrOutputParser()
    rewritten = chain.invoke({"history": format_history(history), "question": question})
    return rewritten.strip() or question


def build_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] Source: {source_label(d)}\n{d.page_content}" for i, d in enumerate(docs, 1)
    )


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
# Document summarisation (map-reduce)
# ---------------------------------------------------------------------------

def load_document_chunks(vectorstore: Chroma, file_hash: str) -> list[str]:
    data = vectorstore.get(where={"file_hash": file_hash}, include=["documents", "metadatas"])
    pairs = sorted(
        zip(data["documents"], data["metadatas"]),
        key=lambda p: (p[1].get("page", 0), p[1].get("start_index", 0)),
    )
    return [text for text, _ in pairs]


def batch_texts(texts: list[str], max_chars: int) -> list[str]:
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

    while sum(map(len, notes)) > limit:
        grouped = batch_texts(notes, limit)
        if len(grouped) >= len(notes):
            break
        report(0.9, "Condensing notes...")
        notes = [notes_chain.invoke({"text": g}) for g in grouped]

    report(0.95, "Writing final summary...")
    final_chain = SUMMARY_FINAL_PROMPT | llm | StrOutputParser()
    return final_chain.invoke({"text": "\n\n".join(notes)}).strip()


# ---------------------------------------------------------------------------
# Answer variants (one per retrieval mode) and their display
# ---------------------------------------------------------------------------

def build_details(result: RetrievalResult, generation_seconds: float) -> dict:
    """Convert a retrieval result into plain data that can live in session state."""

    def rounded(value: float | None, digits: int) -> float | None:
        return None if value is None else round(value, digits)

    rows = []
    for position, c in enumerate(result.chunks, start=1):
        found_by = " + ".join(
            name for name, rank in (("Vector", c.vector_rank), ("BM25", c.bm25_rank)) if rank
        )
        page = c.doc.metadata.get("page")
        rows.append({
            "Used": "✓" if c.selected else "",
            "#": position,
            "Source": c.doc.metadata.get("source", "Unknown"),
            "Page": None if page is None else page + 1,
            "Found by": found_by,
            "Vector rank": c.vector_rank,
            "BM25 rank": c.bm25_rank,
            "RRF score": rounded(c.rrf_score, 4),
            "Rerank score": rounded(c.rerank_score, 3),
            "Vector distance": rounded(c.vector_distance, 3),
        })

    passages = [
        {
            "label": f"[{i}] {source_label(c.doc, ' - ')}",
            "text": " ".join(c.doc.page_content.split())[:600],
        }
        for i, c in enumerate(result.selected, start=1)
    ]
    return {
        "mode": result.mode.value,
        "query": result.query,
        "timings": {**result.timings, "generation": generation_seconds},
        "notes": result.notes,
        "rows": rows,
        "passages": passages,
    }


def run_variant(
    vectorstore: Chroma,
    llm: ChatOllama,
    mode: RetrievalMode,
    query: str,
    question: str,
    history: list[dict],
) -> dict:
    """Retrieve with one mode, stream the answer, and return a storable variant."""
    with st.spinner(f"{mode.value}: retrieving passages..."):
        result = retrieve(vectorstore, mode, query)

    selected = result.selected
    start = perf_counter()
    if selected:
        answer = st.write_stream(
            stream_answer(llm, question, [c.doc for c in selected], history)
        )
    else:
        answer = NOT_FOUND_MESSAGE
        st.markdown(answer)
    generation_seconds = perf_counter() - start

    return {
        "label": mode.value,
        "answer": answer,
        "sources": [f"[{i}] {source_label(c.doc, ' - ')}" for i, c in enumerate(selected, 1)],
        "details": build_details(result, generation_seconds),
    }


def render_sources(sources: list[str]) -> None:
    if sources:
        with st.expander("View retrieved sources"):
            for source in sources:
                st.write(f"📄 {source}")


def render_details(details: dict) -> None:
    with st.expander(f"🔍 Retrieval details - {details['mode']}"):
        timings = " · ".join(f"{name} {secs:.2f}s" for name, secs in details["timings"].items())
        st.caption(f"⏱ {timings}")
        if details["query"]:
            st.caption(f"Search query used: *{details['query']}*")
        for note in details["notes"]:
            st.warning(note)

        df = pd.DataFrame(details["rows"]).dropna(axis=1, how="all")
        for column in ("Page", "Vector rank", "BM25 rank"):
            if column in df:
                df[column] = df[column].astype("Int64")
        st.dataframe(df, hide_index=True, use_container_width=True)

        st.markdown("**Passages sent to the model**")
        for passage in details["passages"]:
            st.markdown(f"**{passage['label']}**\n\n> {passage['text']}")


def render_variant_footer(variant: dict, show_details: bool) -> None:
    render_sources(variant["sources"])
    if show_details:
        render_details(variant["details"])


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

@st.dialog("Document summary", width="large")
def show_summary_dialog(vectorstore: Chroma, llm: ChatOllama, doc: dict) -> None:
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


def render_sidebar(vectorstore: Chroma, llm: ChatOllama) -> UISettings:
    with st.sidebar:
        st.header("🔎 Retrieval Mode")
        mode = RetrievalMode(
            st.radio(
                "Choose retrieval architecture",
                [m.value for m in RetrievalMode],
                index=1,
            )
        )
        st.caption(
            "BM25 + vector search → RRF → Cross-Encoder reranking."
            if mode is RetrievalMode.ENHANCED
            else "Vector similarity search only."
        )
        compare = st.toggle(
            "Compare both modes side by side",
            help="Runs Basic and Enhanced on the same question.",
        )
        show_details = st.toggle(
            "Show retrieval details",
            value=True,
            help="Per-stage ranks, scores, timings and passage text.",
        )

        st.divider()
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
        if st.button(
            "Clear Chat", use_container_width=True, disabled=not st.session_state.messages
        ):
            st.session_state.messages = []
            st.rerun()

        st.caption(
            f"LLM: {CONFIG.llm_model} · Embeddings: {CONFIG.embedding_model} · "
            f"Reranker: {CONFIG.reranker_model.split('/')[-1]}. All data is stored locally."
        )

    return UISettings(mode, compare, show_details)


def render_history(show_details: bool) -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            variants = message.get("variants")
            if message["role"] == "user" or not variants:
                st.markdown(message["content"])
            elif len(variants) == 1:
                st.markdown(variants[0]["answer"])
                render_variant_footer(variants[0], show_details)
            else:
                for column, variant in zip(st.columns(len(variants)), variants):
                    with column:
                        st.markdown(f"**{variant['label']}**")
                        st.markdown(variant["answer"])
                        render_variant_footer(variant, show_details)


def handle_question(
    vectorstore: Chroma, llm: ChatOllama, question: str, settings: UISettings
) -> None:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Understanding your question..."):
                query = condense_question(llm, question, history)

            modes = list(RetrievalMode) if settings.compare else [settings.mode]
            variants: list[dict] = []

            if len(modes) == 1:
                variant = run_variant(vectorstore, llm, modes[0], query, question, history)
                render_variant_footer(variant, settings.show_details)
                variants.append(variant)
            else:
                for column, mode in zip(st.columns(len(modes)), modes):
                    with column:
                        st.markdown(f"**{mode.value}**")
                        variant = run_variant(vectorstore, llm, mode, query, question, history)
                        render_variant_footer(variant, settings.show_details)
                        variants.append(variant)

            st.session_state.messages.append({
                "role": "assistant",
                "content": variants[-1]["answer"],  # used as conversation history
                "variants": variants,
            })
        except Exception:
            logger.exception("Question answering failed")
            st.error("Something went wrong. Please check that Ollama is running and try again.")
            st.session_state.messages.pop()  # don't keep an unanswered question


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

    settings = render_sidebar(vectorstore, llm)
    render_history(settings.show_details)

    if question := st.chat_input("Ask a question about your documents..."):
        handle_question(vectorstore, llm, question, settings)


main()