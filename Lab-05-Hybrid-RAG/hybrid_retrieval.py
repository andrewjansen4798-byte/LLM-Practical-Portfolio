
from pathlib import Path
import re

from rank_bm25 import BM25Okapi

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "university_documents"

EMBEDDING_MODEL = "qwen3-embedding:0.6b"

# Retrieval configuration
BM25_TOP_K = 20
VECTOR_TOP_K = 20

# Number of candidates returned by RRF for reranking
RRF_TOP_K = 10

# Retain this name for compatibility with existing imports
FINAL_TOP_K = RRF_TOP_K

RRF_K = 60


# ==================================================
# 2. INITIALISE EMBEDDINGS AND VECTOR DATABASE
# ==================================================

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings
)


# ==================================================
# 3. TOKENISATION
# ==================================================

def tokenize(text):
    """Convert text into lowercase word tokens."""

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


# ==================================================
# 4. LOAD ALL DOCUMENTS WITH THEIR REAL CHROMA IDs
# ==================================================

def load_documents():
    """
    Load all stored chunks from ChromaDB.

    Each chunk keeps its original ChromaDB ID.
    This ID is essential for correctly combining
    BM25 and vector rankings.
    """

    data = vectorstore.get(
        include=["documents", "metadatas"]
    )

    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []
    ids = data.get("ids") or []

    all_documents = []

    for index, content in enumerate(documents):

        if not content:
            continue

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        )

        document_id = (
            ids[index]
            if index < len(ids)
            else None
        )

        if not document_id:
            continue

        all_documents.append({
            "id": str(document_id),
            "content": content,
            "metadata": metadata or {}
        })

    return all_documents


# ==================================================
# 5. BM25 KEYWORD RETRIEVAL
# ==================================================

def bm25_search(
    question,
    documents,
    top_k=BM25_TOP_K
):
    """Retrieve chunks using BM25 keyword relevance."""

    if not documents or top_k <= 0:
        return []

    tokenized_corpus = [
        tokenize(document["content"])
        for document in documents
    ]

    # Ignore documents that contain no searchable tokens
    if not any(tokenized_corpus):
        return []

    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_question = tokenize(question)

    if not tokenized_question:
        return []

    scores = bm25.get_scores(tokenized_question)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    results = []

    for index in ranked_indices:

        score = float(scores[index])

        # Match the main application:
        # do not return zero-relevance BM25 results.
        if score <= 0:
            continue

        result = documents[index].copy()
        result["bm25_score"] = score

        results.append(result)

        if len(results) >= top_k:
            break

    return results


# ==================================================
# 6. VECTOR SEMANTIC RETRIEVAL
# ==================================================

def vector_search(
    question,
    top_k=VECTOR_TOP_K
):
    """
    Retrieve chunks directly from ChromaDB.

    ChromaDB returns the original IDs, allowing
    RRF to recognise the same chunks found by BM25.
    """

    if top_k <= 0:
        return []

    query_embedding = embeddings.embed_query(question)

    collection = vectorstore._collection

    query_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    ids = query_results.get("ids", [[]])[0]
    contents = query_results.get("documents", [[]])[0]
    metadatas = query_results.get("metadatas", [[]])[0]
    distances = query_results.get("distances", [[]])[0]

    results = []

    for index, document_id in enumerate(ids):

        if not document_id:
            continue

        results.append({
            "id": str(document_id),
            "content": contents[index] or "",
            "metadata": metadatas[index] or {},
            "vector_distance": float(distances[index])
        })

    return results


# ==================================================
# 7. RECIPROCAL RANK FUSION
# ==================================================

def reciprocal_rank_fusion(
    bm25_results,
    vector_results,
    rrf_k=RRF_K,
    top_k=RRF_TOP_K
):
    """
    Combine BM25 and vector rankings using RRF.

    A document appearing in both ranking lists
    receives a contribution from both lists.
    """

    if top_k <= 0:
        return []

    fused_scores = {}
    document_lookup = {}

    ranking_lists = [
        ("bm25", bm25_results),
        ("vector", vector_results)
    ]

    for retrieval_type, result_list in ranking_lists:

        for rank, document in enumerate(
            result_list,
            start=1
        ):

            document_id = document["id"]

            if document_id not in fused_scores:
                fused_scores[document_id] = {
                    "bm25_contribution": 0.0,
                    "vector_contribution": 0.0,
                    "rrf_score": 0.0
                }

            contribution = 1.0 / (rrf_k + rank)

            fused_scores[document_id][
                f"{retrieval_type}_contribution"
            ] += contribution

            fused_scores[document_id]["rrf_score"] += contribution

            document_lookup[document_id] = document

    ranked_ids = sorted(
        fused_scores,
        key=lambda document_id: (
            fused_scores[document_id]["rrf_score"]
        ),
        reverse=True
    )

    final_results = []

    for document_id in ranked_ids[:top_k]:

        result = document_lookup[document_id].copy()

        result.update(
            fused_scores[document_id]
        )

        result["id"] = document_id

        final_results.append(result)

    return final_results


# ==================================================
# 8. COMPLETE HYBRID RETRIEVAL
# ==================================================

def hybrid_retrieve(
    question,
    top_k=RRF_TOP_K
):
    """
    Execute the complete hybrid retrieval process:

    1. BM25 keyword retrieval (Top 20)
    2. Vector semantic retrieval (Top 20)
    3. Reciprocal Rank Fusion (Top 10 by default)

    The fused results are passed to the Cross-Encoder
    reranker by the enhanced RAG pipeline.
    """

    documents = load_documents()

    if not documents:
        return {
            "bm25_results": [],
            "vector_results": [],
            "fused_results": [],
            "overlap_count": 0
        }

    # Stage 1: BM25 retrieval
    bm25_results = bm25_search(
        question,
        documents,
        top_k=BM25_TOP_K
    )

    # Stage 2: Vector retrieval
    vector_results = vector_search(
        question,
        top_k=VECTOR_TOP_K
    )

    # Identify documents retrieved by both methods
    bm25_ids = {
        document["id"]
        for document in bm25_results
    }

    vector_ids = {
        document["id"]
        for document in vector_results
    }

    overlap_count = len(
        bm25_ids.intersection(vector_ids)
    )

    # Stage 3: Reciprocal Rank Fusion
    fused_results = reciprocal_rank_fusion(
        bm25_results,
        vector_results,
        rrf_k=RRF_K,
        top_k=top_k
    )

    return {
        "bm25_results": bm25_results,
        "vector_results": vector_results,
        "fused_results": fused_results,
        "overlap_count": overlap_count
    }


# ==================================================
# 9. TERMINAL TEST
# ==================================================

if __name__ == "__main__":

    test_question = (
        "What kinds of files should be included "
        "in the GitHub repository?"
    )

    print("\nHYBRID RETRIEVAL VALIDATION")
    print("=" * 65)

    results = hybrid_retrieve(
        test_question,
        top_k=RRF_TOP_K
    )

    print("\nBM25 RESULTS:")

    for rank, document in enumerate(
        results["bm25_results"][:5],
        start=1
    ):

        print(
            f"{rank}. ID: {document['id']} "
            f"| Score: {document['bm25_score']:.4f}"
        )

        print(
            "Source:",
            document["metadata"].get("source", "Unknown")
        )

    print("\nVECTOR RESULTS:")

    for rank, document in enumerate(
        results["vector_results"][:5],
        start=1
    ):

        print(
            f"{rank}. ID: {document['id']} "
            f"| Distance: {document['vector_distance']:.4f}"
        )

        print(
            "Source:",
            document["metadata"].get("source", "Unknown")
        )

    print("\nRRF FUSED RESULTS:")

    for rank, document in enumerate(
        results["fused_results"],
        start=1
    ):

        print(f"\nRank: {rank}")

        print("ID:", document["id"])

        print(
            "RRF Score:",
            round(document["rrf_score"], 6)
        )

        print(
            "BM25 Contribution:",
            round(document["bm25_contribution"], 6)
        )

        print(
            "Vector Contribution:",
            round(document["vector_contribution"], 6)
        )

        print(
            "Source:",
            document["metadata"].get("source", "Unknown")
        )

    print("\n" + "=" * 65)

    print(
        "BM25 result count:",
        len(results["bm25_results"])
    )

    print(
        "Vector result count:",
        len(results["vector_results"])
    )

    print(
        "Shared document IDs:",
        results["overlap_count"]
    )

    print(
        "Unique fused document count:",
        len({
            document["id"]
            for document in (
                results["bm25_results"]
                + results["vector_results"]
            )
        })
    )

    print("\nHybrid retrieval validation completed.")
