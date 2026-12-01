# University RAG Assistant – Hybrid Retrieval and Reranking

## 1. Project Overview

The University RAG Assistant is a Retrieval-Augmented Generation (RAG) application developed to answer questions using information contained in university PDF documents.

The application uses locally running Large Language Models (LLMs) through Ollama. It supports two retrieval architectures:

- **Basic RAG:** Uses dense vector similarity search to retrieve relevant document chunks.
- **Enhanced RAG:** Combines BM25 keyword retrieval and dense vector retrieval using Reciprocal Rank Fusion (RRF), followed by Cross-Encoder reranking.

This project investigates whether hybrid retrieval and reranking improve retrieval performance compared with traditional vector-based RAG.

**Group:** Group 1 – Hybrid Retrieval and Reranking

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| LangChain | RAG pipeline and document processing |
| Ollama | Local LLM and embedding execution |
| Llama 3.2 | Answer generation |
| Qwen3 Embedding 0.6B | Text embedding generation |
| ChromaDB | Vector database |
| BM25 | Keyword-based retrieval |
| Reciprocal Rank Fusion | Combining retrieval rankings |
| Sentence Transformers | Cross-Encoder reranking |
| PyPDF | PDF document processing |
| Pandas | Evaluation data processing |
| Matplotlib | Evaluation visualisation |

## 3. System Requirements

- Windows 10 or Windows 11
- Python 3.10 or later, subject to package compatibility
- Ollama installed and running
- Internet connection for initial package and model downloads
- Sufficient RAM and disk space for the selected models

## 4. Installation and Setup

### Step 1: Open the Project

Clone or download the repository and open the `Lab-05-Hybrid-RAG` folder in Visual Studio Code.

All commands below should be executed from this folder.

### Step 2: Create a Virtual Environment

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Install and Configure Ollama

Download Ollama from:

https://ollama.com/

Download the required models:

   powershell
ollama pull llama3.2
ollama pull qwen3-embedding:0.6b


Make sure Ollama is running before starting the application.

The Cross-Encoder model is downloaded by Sentence Transformers when it is first required.

### Step 5: Run the Application

   powershell
streamlit run app.py


The application should open in your default browser.

If it does not open automatically, visit:

http://localhost:8501

## 5. Application Features

### 5.1 PDF Document Management

- Upload university PDF documents.
- Extract text from uploaded documents.
- Split documents into smaller chunks.
- Generate embeddings and store them in ChromaDB.
- View documents in the knowledge base.
- Delete uploaded documents.

### 5.2 Basic RAG

Basic RAG uses dense vector similarity search to retrieve relevant document chunks.

Processing flow:

1. Receive the user's question.
2. Generate a query embedding.
3. Search ChromaDB using vector similarity.
4. Retrieve the top relevant chunks.
5. Send the retrieved context to Llama 3.2.
6. Generate an answer grounded in the available documents.

### 5.3 Enhanced RAG – Group 1 Implementation

Enhanced RAG implements hybrid retrieval and reranking.

Processing flow:

1. Receive the user's question.
2. Perform dense vector retrieval.
3. Perform BM25 keyword retrieval.
4. Combine the retrieval rankings using Reciprocal Rank Fusion.
5. Apply Cross-Encoder reranking.
6. Select the most relevant document chunks.
7. Pass the selected context to Llama 3.2.
8. Generate an answer with source references.

### 5.4 Comparison and Retrieval Inspection

The application provides:

- Basic RAG and Enhanced RAG selection.
- Side-by-side comparison of both retrieval methods.
- Retrieval rankings and scores.
- BM25 and vector retrieval information.
- RRF and reranking scores.
- Retrieved document passages.
- Source document and page references.

## 6. Evaluation

The `evaluation` folder contains the evaluation questions and experimental results used to compare Basic RAG and Enhanced RAG.

The evaluation considers:

- Recall@5
- Mean Reciprocal Rank (MRR)
- Answer correctness
- Abstention accuracy
- Retrieval latency
- Total response time

The experimental comparison also examines the contribution of individual retrieval stages:

1. BM25 retrieval
2. Dense vector retrieval
3. Hybrid retrieval with RRF
4. Hybrid retrieval with RRF and Cross-Encoder reranking

### Evaluation Commands

Run the enhanced evaluation:

   powershell
python evaluation_enhanced.py


Generate the comparison report and visualisation:

   powershell
python compare_results.py


The comparison outputs are saved in the `evaluation` folder.

**Evaluation note:** Answer correctness requires manual assessment against the reference answers. Blank correctness scores should not be interpreted as zero or as completed evaluation results.

## 7. System Architecture

The system architecture is provided in:

`architecture.svg`

It illustrates the document indexing process, dense and keyword indexing, hybrid retrieval, Reciprocal Rank Fusion, Cross-Encoder reranking and answer generation.

## 8. Project Structure

   text
Lab-05-Hybrid-RAG/
│
├── app.py
├── ingest.py
├── rag_pipeline.py
├── enhanced_rag_pipeline.py
├── hybrid_retrieval.py
├── reranker.py
├── evaluation.py
├── evaluation_enhanced.py
├── compare_results.py
│
├── architecture.svg
├── README.md
├── requirements.txt
├── .gitignore
│
├── documents/
│
├── chroma_db/
│
└── evaluation/
    ├── evaluation_questions.csv
    ├── baseline_results.csv
    ├── baseline_results_6q.csv
    ├── enhanced_results.csv
    ├── enhanced_results_6q.csv
    ├── comparison_summary.csv
    ├── comparison_summary.md
    └── comparison_chart.png


The evaluation folder may contain additional datasets and historical result files.

The `chroma_db` folder stores the local vector database. It is generated data and should not normally be committed to GitHub.

## 9. Group 1 – Hybrid Retrieval and Reranking

This project implements the Group 1 enhancement:

**Hybrid Retrieval and Reranking**

The enhanced architecture combines keyword-based and semantic retrieval to improve the relevance of retrieved document chunks.

Reciprocal Rank Fusion combines the rankings, while Cross-Encoder reranking improves the final ordering of retrieved passages.

The performance of the enhanced approach is evaluated against the Basic RAG baseline using the same evaluation questions and experimental metrics.

## 10. Project Purpose

This project demonstrates the implementation and evaluation of advanced RAG retrieval techniques for a university knowledge assistant.

It investigates the benefits and computational trade-offs of hybrid retrieval and reranking compared with traditional dense vector retrieval.