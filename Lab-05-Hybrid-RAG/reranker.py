
from sentence_transformers import CrossEncoder


# ==================================================
# 1. RERANKER CONFIGURATION
# ==================================================

# A cross-encoder model that scores question-document pairs.
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Number of documents to return after reranking.
FINAL_TOP_K = 5


# ==================================================
# 2. LOAD CROSS-ENCODER MODEL
# ==================================================

print("Loading Cross-Encoder reranker...")

reranker_model = CrossEncoder(MODEL_NAME)

print("Cross-Encoder model loaded successfully.")


# ==================================================
# 3. RERANK DOCUMENTS
# ==================================================

def rerank_documents(
    question,
    documents,
    top_k=FINAL_TOP_K
):
    """
    Score each document against the user's question
    and return the most relevant documents first.

    Each document must contain:
        - content
        - metadata
    """

    if not documents:
        return []

    pairs = [
        [question, document["content"]]
        for document in documents
    ]

    scores = reranker_model.predict(pairs)

    scored_documents = []

    for document, score in zip(documents, scores):

        result = document.copy()

        result["reranker_score"] = float(score)

        scored_documents.append(result)

    scored_documents.sort(
        key=lambda item: item["reranker_score"],
        reverse=True
    )

    return scored_documents[:top_k]


# ==================================================
# 4. TERMINAL TEST
# ==================================================

if __name__ == "__main__":

    test_question = (
        "What kinds of files should be included "
        "in the GitHub repository?"
    )

    test_documents = [
        {
            "content": (
                "The repository should include code files, "
                "Jupyter notebooks, screenshots, outputs "
                "and experimental results."
            ),
            "metadata": {
                "source": "Example document 1"
            }
        },
        {
            "content": (
                "The university assessment requires students "
                "to maintain a GitHub repository."
            ),
            "metadata": {
                "source": "Example document 2"
            }
        },
        {
            "content": (
                "A README file explains the purpose and "
                "contents of a repository."
            ),
            "metadata": {
                "source": "Example document 3"
            }
        }
    ]

    print("\nCROSS-ENCODER RERANKING TEST")
    print("=" * 60)

    results = rerank_documents(
        test_question,
        test_documents
    )

    for rank, document in enumerate(results, start=1):

        print(f"\nRank: {rank}")

        print(
            "Score:",
            round(document["reranker_score"], 4)
        )

        print(
            "Source:",
            document["metadata"]["source"]
        )

        print(
            "Content:",
            document["content"]
        )

        print("-" * 60)

    print("\nReranking test completed.")
