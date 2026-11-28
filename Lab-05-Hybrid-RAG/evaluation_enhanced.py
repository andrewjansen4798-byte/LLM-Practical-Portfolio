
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

# Retrieval evaluation cutoff
EVALUATION_TOP_K = 5

# Number of passages sent to the LLM
GENERATION_TOP_K = 4

# Number of candidates returned by RRF
RRF_TOP_K = 10

NOT_FOUND_MESSAGE = (
    "I could not find this information in the available documents."
)

# Retrieval stages evaluated for the ablation study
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

if questions_df["question_id"].duplicated().any():
    raise ValueError(
        "Duplicate question IDs found in the evaluation dataset."
    )


# --------------------------------------------------
# 3. HELPER FUNCTIONS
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

    actual_source = get_source_name(document)

    if actual_source.lower() != str(expected_document).strip().lower():
        return False

    if pd.notna(expected_page):

        try:
            expected_page_number = int(expected_page)
        except (ValueError, TypeError):
            return False

        if get_page_number(document) != expected_page_number:
            return False

    return True


def find_relevant_ranks(
    documents,
    expected_document,
    expected_page
):
    return [
        rank
        for rank, document in enumerate(documents, start=1)
        if is_relevant(
            document,
            expected_document,
            expected_page
        )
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

    print(
        f"Evaluating {question_id}: {question}"
    )

    total_start = time.perf_counter()

    # ----------------------------------------------
    # Stage 1: BM25 + vector retrieval + RRF
    # ----------------------------------------------

    hybrid_start = time.perf_counter()

    retrieval = hybrid_retrieve(
        question,
        top_k=RRF_TOP_K
    )

    hybrid_time = time.perf_counter() - hybrid_start

    bm25_docs = retrieval["bm25_results"]

    vector_docs = retrieval["vector_results"]

    fused_docs = retrieval["fused_results"]

    # ----------------------------------------------
    # Stage 2: Cross-Encoder reranking
    # ----------------------------------------------

    rerank_start = time.perf_counter()

    # Rerank all RRF candidates, not just four or five.
    reranked_all = rerank_documents(
        question,
        fused_docs,
        top_k=len(fused_docs)
    )

    rerank_time = time.perf_counter() - rerank_start

    retrieval_time = hybrid_time + rerank_time

    # ----------------------------------------------
    # Stage 3: Separate evaluation and generation
    # ----------------------------------------------

    # First five reranked passages are used for
    # Recall@5 and MRR evaluation.
    reranked_top5 = reranked_all[:EVALUATION_TOP_K]

    # Only the first four passages are sent to the LLM.
    # This matches the actual Streamlit application.
    generation_docs = reranked_all[:GENERATION_TOP_K]

    # ----------------------------------------------
    # Stage 4: Calculate retrieval metrics
    # ----------------------------------------------

    stage_documents = {
        "bm25": bm25_docs[:EVALUATION_TOP_K],
        "vector": vector_docs[:EVALUATION_TOP_K],
        "rrf": fused_docs[:EVALUATION_TOP_K],
        "reranked": reranked_top5,
    }

    stage_metrics = {}

    stage_ranks = {}

    for stage, documents in stage_documents.items():

        ranks = find_relevant_ranks(
            documents,
            expected_document,
            expected_page
        )

        recall, reciprocal_rank = recall_and_rr(
            ranks,
            answerable
        )

        stage_ranks[stage] = ranks

        stage_metrics[f"recall_at_5_{stage}"] = recall

        stage_metrics[f"rr_{stage}"] = reciprocal_rank

    # ----------------------------------------------
    # Stage 5: Prepare context for answer generation
    # ----------------------------------------------

    context_parts = []

    for document in generation_docs:

        context_parts.append(
            f"Source: {get_source_name(document)}, "
            f"Page: {get_page_number(document)}\n"
            f"{document['content']}"
        )

    context = "\n\n".join(context_parts)

    # ----------------------------------------------
    # Stage 6: Generate answer using Llama 3.2
    # ----------------------------------------------

    generation_start = time.perf_counter()

    if context.strip():

        response = (prompt | llm).invoke({
            "context": context,
            "question": question
        })

        generated_answer = response.content

    else:
        generated_answer = NOT_FOUND_MESSAGE

    generation_time = time.perf_counter() - generation_start

    total_time = time.perf_counter() - total_start

    # ----------------------------------------------
    # Stage 7: Collect retrieved sources
    # ----------------------------------------------

    retrieved_sources = [
        f"{get_source_name(document)} "
        f"(Page {get_page_number(document)})"
        for document in generation_docs
    ]

    # ----------------------------------------------
    # Stage 8: Store evaluation results
    # ----------------------------------------------

    results.append({

        "question_id": question_id,

        "question": question,

        "reference_answer": reference_answer,

        "generated_answer": generated_answer,

        "answerable": answerable,

        "relevant_document": expected_document,

        "relevant_page": expected_page,

        "retrieved_sources": " | ".join(retrieved_sources),

        # Relevant ranks within the reranked Top 5.
        "relevant_ranks": str(stage_ranks["reranked"]),

        # Main retrieval metrics.
        "recall_at_5": stage_metrics["recall_at_5_reranked"],

        "reciprocal_rank": stage_metrics["rr_reranked"],

        # Stage-by-stage retrieval metrics.
        **stage_metrics,

        # Timing measurements.
        "retrieval_time_seconds": round(retrieval_time, 4),

        "hybrid_time_seconds": round(hybrid_time, 4),

        "rerank_time_seconds": round(rerank_time, 4),

        "generation_time_seconds": round(generation_time, 4),

        "total_time_seconds": round(total_time, 4),

        # To be manually evaluated later.
        "answer_correctness": ""

    })

    print("\nGenerated answer:", generated_answer)

    print(
        "Relevant ranks (reranked Top 5):",
        stage_ranks["reranked"]
    )

    print(
        "Passages sent to LLM:",
        len(generation_docs)
    )

    print("-" * 60)


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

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

print("\nTotal evaluation questions:", len(results_df))

print("Answerable questions:", len(answerable_results))

print(
    "Unanswerable questions:",
    len(results_df) - len(answerable_results)
)

if not answerable_results.empty:

    print("\nStage-by-stage retrieval quality (Top 5):")

    print(
        f"{'Stage':<12}"
        f"{'Recall@5':>12}"
        f"{'MRR':>12}"
    )

    for stage in STAGES:

        recall = answerable_results[
            f"recall_at_5_{stage}"
        ].mean()

        mrr = answerable_results[
            f"rr_{stage}"
        ].mean()

        print(
            f"{stage:<12}"
            f"{recall:>12.4f}"
            f"{mrr:>12.4f}"
        )

    print(
        "\nAverage retrieval time:",
        round(results_df["retrieval_time_seconds"].mean(), 4),
        "seconds"
    )

    print(
        "Average hybrid retrieval time:",
        round(results_df["hybrid_time_seconds"].mean(), 4),
        "seconds"
    )

    print(
        "Average reranking time:",
        round(results_df["rerank_time_seconds"].mean(), 4),
        "seconds"
    )

    print(
        "Average generation time:",
        round(results_df["generation_time_seconds"].mean(), 4),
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

print(
    "\nEvaluation methodology: Recall@5 and MRR use the "
    "first five reranked passages. Answer generation uses "
    "the first four passages."
)

print("\nEnhanced evaluation completed.")
