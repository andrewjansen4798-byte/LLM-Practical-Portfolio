
from pathlib import Path
import time
import pandas as pd

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate


# --------------------------------------------------
# 1. PROJECT SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

EVALUATION_FILE = BASE_DIR / "evaluation" / "evaluation_questions.csv"
OUTPUT_FILE = BASE_DIR / "evaluation" / "baseline_results.csv"
CHROMA_DIR = BASE_DIR / "chroma_db"

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2"

TOP_K = 5


# --------------------------------------------------
# 2. CHECK REQUIRED FILES
# --------------------------------------------------

if not EVALUATION_FILE.exists():
    raise FileNotFoundError(
        f"Evaluation dataset not found: {EVALUATION_FILE}"
    )

if not CHROMA_DIR.exists():
    raise FileNotFoundError(
        f"ChromaDB folder not found: {CHROMA_DIR}"
    )

print("Loading evaluation dataset...")

questions_df = pd.read_csv(EVALUATION_FILE)

required_columns = [
    "question_id",
    "question",
    "reference_answer",
    "relevant_document",
    "relevant_page",
]

missing_columns = [
    column for column in required_columns
    if column not in questions_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing CSV columns: {missing_columns}"
    )


# --------------------------------------------------
# 3. CONNECT TO CHROMADB AND OLLAMA
# --------------------------------------------------

print("Connecting to ChromaDB and Ollama...")

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)

vectorstore = Chroma(
    collection_name="university_documents",
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings,
)

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0,
    num_ctx=8192,
)


# --------------------------------------------------
# 4. BASIC RAG PROMPT
# --------------------------------------------------

prompt = ChatPromptTemplate.from_template(
    """
You are a university knowledge assistant.

Answer the question using ONLY the supplied context.

If the context does not contain the answer, respond:
"I could not find this information in the available documents."

Do not invent information.

Context:
{context}

Question:
{question}

Answer:
"""
)


# --------------------------------------------------
# 5. HELPER FUNCTIONS
# --------------------------------------------------

def get_source_name(document):
    source = document.metadata.get("source", "")
    return Path(str(source)).name if source else ""


def get_page_number(document):
    page = document.metadata.get("page")

    if page is None:
        return None

    try:
        return int(page) + 1
    except (ValueError, TypeError):
        return None


def is_relevant(document, expected_document, expected_page):
    actual_document = get_source_name(document)

    if not expected_document:
        return False

    if actual_document.lower() != str(expected_document).strip().lower():
        return False

    if pd.notna(expected_page):
        actual_page = get_page_number(document)

        if actual_page != int(expected_page):
            return False

    return True


# --------------------------------------------------
# 6. EVALUATE EACH QUESTION
# --------------------------------------------------

results = []

print("\nStarting baseline RAG evaluation...\n")

for index, row in questions_df.iterrows():

    question_id = row["question_id"]
    question = str(row["question"])

    reference_answer = (
        "" if pd.isna(row["reference_answer"])
        else str(row["reference_answer"])
    )

    expected_document = (
        "" if pd.isna(row["relevant_document"])
        else str(row["relevant_document"])
    )

    expected_page = row["relevant_page"]

    answerable = bool(expected_document)

    print(f"Evaluating {question_id}: {question}")

    total_start = time.perf_counter()

    # ----------------------------------------------
    # Retrieve top 5 documents using vector search
    # ----------------------------------------------

    retrieval_start = time.perf_counter()

    retrieved_docs = vectorstore.similarity_search(
        question,
        k=TOP_K
    )

    retrieval_time = time.perf_counter() - retrieval_start

    # ----------------------------------------------
    # Check whether relevant information was found
    # ----------------------------------------------

    relevant_ranks = []

    for rank, document in enumerate(retrieved_docs, start=1):

        if is_relevant(
            document,
            expected_document,
            expected_page
        ):
            relevant_ranks.append(rank)

    if answerable and relevant_ranks:
        recall_at_5 = 1.0
        reciprocal_rank = 1.0 / relevant_ranks[0]
    elif answerable:
        recall_at_5 = 0.0
        reciprocal_rank = 0.0
    else:
        recall_at_5 = None
        reciprocal_rank = None

    # ----------------------------------------------
    # Prepare context
    # ----------------------------------------------

    context_parts = []

    for document in retrieved_docs:

        source = get_source_name(document)
        page = get_page_number(document)

        context_parts.append(
            f"Source: {source}, Page: {page}\n"
            f"{document.page_content}"
        )

    context = "\n\n".join(context_parts)

    # ----------------------------------------------
    # Generate answer using Llama 3.2
    # ----------------------------------------------

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    generated_answer = response.content

    total_time = time.perf_counter() - total_start

    # ----------------------------------------------
    # Record retrieved source information
    # ----------------------------------------------

    retrieved_sources = []

    for document in retrieved_docs:

        retrieved_sources.append(
            f"{get_source_name(document)} "
            f"(Page {get_page_number(document)})"
        )

    results.append({
        "question_id": question_id,
        "question": question,
        "reference_answer": reference_answer,
        "generated_answer": generated_answer,
        "answerable": answerable,
        "relevant_document": expected_document,
        "relevant_page": expected_page,
        "retrieved_sources": " | ".join(retrieved_sources),
        "relevant_ranks": str(relevant_ranks),
        "recall_at_5": recall_at_5,
        "reciprocal_rank": reciprocal_rank,
        "retrieval_time_seconds": round(retrieval_time, 4),
        "total_time_seconds": round(total_time, 4),
        "answer_correctness": ""
    })

    print("Generated answer:", generated_answer)
    print("Relevant ranks:", relevant_ranks)
    print("-" * 60)


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# 8. DISPLAY EVALUATION METRICS
# --------------------------------------------------

answerable_results = results_df[
    results_df["answerable"] == True
]

print("\n========== BASELINE RAG RESULTS ==========")

if not answerable_results.empty:

    print(
        "Mean Recall@5:",
        round(answerable_results["recall_at_5"].mean(), 4)
    )

    print(
        "Mean MRR:",
        round(answerable_results["reciprocal_rank"].mean(), 4)
    )

    print(
        "Average retrieval time:",
        round(
            results_df["retrieval_time_seconds"].mean(),
            4
        ),
        "seconds"
    )

    print(
        "Average total time:",
        round(
            results_df["total_time_seconds"].mean(),
            4
        ),
        "seconds"
    )

print("\nResults saved to:", OUTPUT_FILE)

print(
    "\nIMPORTANT: Review the generated answers and manually "
    "fill in the answer_correctness column."
)

print("\nBaseline evaluation completed.")
