
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

from hybrid_retrieval import hybrid_retrieve
from reranker import rerank_documents


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

LLM_MODEL = "llama3.2"

# Number of candidates returned by RRF.
RRF_TOP_K = 10

# Number of passages sent to the LLM after reranking.
FINAL_TOP_K = 4


# ==================================================
# 2. INITIALISE LANGUAGE MODEL
# ==================================================

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0,
    num_ctx=8192
)


# ==================================================
# 3. ANSWERING PROMPT
# ==================================================

prompt = ChatPromptTemplate.from_template(
    """
You are a university knowledge assistant.

Answer the question using ONLY the supplied context.

If the answer is not available in the context,
respond exactly:

"I could not find this information in the available documents."

Do not invent facts or information.

Use the supplied source information to support your answer.
Be clear and concise.

Context:
{context}

Question:
{question}

Answer:
"""
)


# ==================================================
# 4. ENHANCED RAG PIPELINE
# ==================================================

def enhanced_rag_answer(question):
    """
    Complete enhanced RAG workflow:

    1. BM25 keyword retrieval (Top 20)
    2. Vector semantic retrieval (Top 20)
    3. Reciprocal Rank Fusion (Top 10)
    4. Cross-Encoder reranking
    5. Select final Top 4 passages
    6. Generate answer with Llama 3.2
    """

    # ----------------------------------------------
    # Stage 1: Hybrid retrieval
    # ----------------------------------------------

    retrieval_results = hybrid_retrieve(
        question,
        top_k=RRF_TOP_K
    )

    bm25_results = retrieval_results["bm25_results"]

    vector_results = retrieval_results["vector_results"]

    fused_results = retrieval_results["fused_results"]

    # ----------------------------------------------
    # Stage 2: Cross-Encoder reranking
    # ----------------------------------------------

    reranked_results = rerank_documents(
        question,
        fused_results,
        top_k=FINAL_TOP_K
    )

    # ----------------------------------------------
    # Stage 3: Prepare final context
    # ----------------------------------------------

    context_parts = []

    sources = []

    for document in reranked_results:

        content = document["content"]

        metadata = document.get("metadata", {})

        source = metadata.get("source", "Unknown")

        page = metadata.get("page")

        if page is not None:
            try:
                page = int(page) + 1
            except (ValueError, TypeError):
                pass

        context_parts.append(
            f"Source: {source}, Page: {page}\n{content}"
        )

        sources.append({
            "source": source,
            "page": page,
            "content": content
        })

    context = "\n\n".join(context_parts)

    # ----------------------------------------------
    # Handle empty retrieval results
    # ----------------------------------------------

    if not context.strip():

        return {
            "answer": (
                "I could not find this information "
                "in the available documents."
            ),
            "sources": [],
            "bm25_results": bm25_results,
            "vector_results": vector_results,
            "fused_results": fused_results,
            "reranked_results": reranked_results
        }

    # ----------------------------------------------
    # Stage 4: Generate final answer
    # ----------------------------------------------

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return {
        "answer": response.content,
        "sources": sources,
        "bm25_results": bm25_results,
        "vector_results": vector_results,
        "fused_results": fused_results,
        "reranked_results": reranked_results
    }


# ==================================================
# 5. TERMINAL TEST
# ==================================================

if __name__ == "__main__":

    test_question = (
        "What kinds of files should be included "
        "in the GitHub repository?"
    )

    print("\nENHANCED RAG PIPELINE TEST")
    print("=" * 60)

    result = enhanced_rag_answer(test_question)

    print("\nFINAL ANSWER:")
    print(result["answer"])

    print("\nFINAL RERANKED SOURCES:")

    for rank, source in enumerate(
        result["sources"],
        start=1
    ):

        print(f"\n{rank}. {source['source']}")

        print("Page:", source["page"])

    print("\nNumber of BM25 results:",
          len(result["bm25_results"]))

    print("Number of vector results:",
          len(result["vector_results"]))

    print("Number of RRF results:",
          len(result["fused_results"]))

    print("Number of final reranked chunks:",
          len(result["reranked_results"]))

    print("\nEnhanced RAG test completed.")
