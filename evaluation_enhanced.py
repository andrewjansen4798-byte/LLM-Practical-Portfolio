from pathlib import Path
import time
import pandas as pd

from hybrid_retrieval import hybrid_retrieve
from reranker import rerank_documents
from enhanced_rag_pipeline import llm, prompt


# --------------------------------------------------
# 1. PROJECT SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

EVALUATION_FILE = BASE_DIR / "evaluation" / "evaluation_questions.csv"
OUTPUT_FILE = BASE_DIR / "evaluation" / "enhanced_results.csv"

TOP_K = 5

NOT_FOUND_MESSAGE = "I could not find this information in the available documents."

# The retrieval stages that are evaluated (gives a free ablation study)
STAGES = ["bm25", "vector", "rrf", "reranked"]


# --------------------------------------------------
# 2. CHECK REQUIRED FILES
# --------------------------------------------------

if not EVALUATION_FILE.exists():
    raise FileNotFoundError(
        f"Evaluation dataset not found: {EVALUATION_FILE}"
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
# 3. HELPER FUNCTIONS (same logic as the baseline)
# --------------------------------------------------

def get_source_name(document):
    source = document["metadata"].get("source", "")
    return Path(str(source)).name if source else ""


def get_page_number(document):
    page = document["metadata"].get("page")

    if page is None:
        return None

    try:
        return int(page) + 1
    except (ValueError, TypeError):
        return None


def is_relevant(document, expected_document, expected_page):
    if not expected_document:
        return False

    if get_source_name(document).lower() != str(expected_document).strip().lower():
        return False

    if pd.notna(expected_page):
        if get_page_number(document) != int(expected_page):
            return False

    return True


def find_relevant_ranks(documents, expected_document, expected_page):
    return [
        rank
        for rank, document in enumerate(documents, start=1)
        if is_relevant(document, expected_document, expected_page)
    ]


def recall_and_rr(ranks, answerable):
    if not answerable:
        return None, None

    if ranks:
        return 1.0, 1.0 / ranks[0]

    return 0.0, 0.0


# --------------------------------------------------
# 4. EVALUATE EACH QUESTION
# --------------------------------------------------

results = []

print("\nStarting ENHANCED RAG evaluation...\n")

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
    # Stage 1: BM25 + vector retrieval + RRF
    # ----------------------------------------------

    start = time.perf_counter()

    retrieval = hybrid_retrieve(question, top_k=20)

    hybrid_time = time.perf_counter() - start

    bm25_docs = retrieval["bm25_results"]
    vector_docs = retrieval["vector_results"]
    fused_docs = retrieval["fused_results"]

    # ----------------------------------------------
    # Stage 2: Cross-Encoder reranking
    # ----------------------------------------------

    start = time.perf_counter()

    reranked_docs = rerank_documents(
        question,
        fused_docs,
        top_k=TOP_K
    )

    rerank_time = time.perf_counter() - start

    retrieval_time = hybrid_time + rerank_time

    # ----------------------------------------------
    # Metrics for every stage (top 5 of each)
    # ----------------------------------------------

    stage_documents = {
        "bm25": bm25_docs[:TOP_K],
        "vector": vector_docs[:TOP_K],
        "rrf": fused_docs[:TOP_K],
        "reranked": reranked_docs,
    }

    stage_metrics = {}
    stage_ranks = {}

    for stage, documents in stage_documents.items():

        ranks = find_relevant_ranks(
            documents,
            expected_document,
            expected_page
        )

        recall, rr = recall_and_rr(ranks, answerable)

        stage_ranks[stage] = ranks
        stage_metrics[f"recall_at_5_{stage}"] = recall
        stage_metrics[f"rr_{stage}"] = rr

    # ----------------------------------------------
    # Prepare context from the reranked chunks
    # ----------------------------------------------

    context_parts = []

    for document in reranked_docs:

        context_parts.append(
            f"Source: {get_source_name(document)}, "
            f"Page: {get_page_number(document)}\n"
            f"{document['content']}"
        )

    context = "\n\n".join(context_parts)

    # ----------------------------------------------
    # Generate answer using Llama 3.2
    # ----------------------------------------------

    if context.strip():

        response = (prompt | llm).invoke({
            "context": context,
            "question": question
        })

        generated_answer = response.content

    else:
        generated_answer = NOT_FOUND_MESSAGE

    total_time = time.perf_counter() - total_start

    retrieved_sources = [
        f"{get_source_name(document)} (Page {get_page_number(document)})"
        for document in reranked_docs
    ]

    results.append({
        "question_id": question_id,
        "question": question,
        "reference_answer": reference_answer,
        "generated_answer": generated_answer,
        "answerable": answerable,
        "relevant_document": expected_document,
        "relevant_page": expected_page,
        "retrieved_sources": " | ".join(retrieved_sources),
        "relevant_ranks": str(stage_ranks["reranked"]),
        "recall_at_5": stage_metrics["recall_at_5_reranked"],
        "reciprocal_rank": stage_metrics["rr_reranked"],
        **stage_metrics,
        "retrieval_time_seconds": round(retrieval_time, 4),
        "hybrid_time_seconds": round(hybrid_time, 4),
        "rerank_time_seconds": round(rerank_time, 4),
        "total_time_seconds": round(total_time, 4),
        "answer_correctness": ""
    })

    print("Generated answer:", generated_answer)
    print("Relevant ranks (reranked):", stage_ranks["reranked"])
    print("-" * 60)


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# 6. DISPLAY EVALUATION METRICS
# --------------------------------------------------

answerable_results = results_df[
    results_df["answerable"] == True
]

print("\n========== ENHANCED RAG RESULTS ==========")

if not answerable_results.empty:

    print("\nStage-by-stage retrieval quality (top 5):")
    print(f"{'Stage':<12}{'Recall@5':>10}{'MRR':>10}")

    for stage in STAGES:

        recall = answerable_results[f"recall_at_5_{stage}"].mean()
        mrr = answerable_results[f"rr_{stage}"].mean()

        print(f"{stage:<12}{recall:>10.4f}{mrr:>10.4f}")

    print(
        "\nAverage retrieval time:",
        round(results_df["retrieval_time_seconds"].mean(), 4),
        "seconds"
    )

    print(
        "Average rerank time:",
        round(results_df["rerank_time_seconds"].mean(), 4),
        "seconds"
    )

    print(
        "Average total time:",
        round(results_df["total_time_seconds"].mean(), 4),
        "seconds"
    )

print("\nResults saved to:", OUTPUT_FILE)

print(
    "\nIMPORTANT: Review the generated answers and manually "
    "fill in the answer_correctness column."
)

print("\nEnhanced evaluation completed.")