# University RAG Assistant – Hybrid Retrieval and Reranking

## 1. Project Overview

The University RAG Assistant is a Retrieval-Augmented Generation (RAG) application developed to answer questions using information contained in university PDF documents.

The application uses locally running Large Language Models (LLMs) through Ollama. It supports two retrieval architectures:

- **Basic RAG:** Uses dense vector similarity search to retrieve relevant document chunks.
- **Enhanced RAG:** Combines BM25 keyword retrieval and dense vector retrieval using Reciprocal Rank Fusion (RRF), followed by Cross-Encoder reranking.

The purpose of the project is to investigate whether hybrid retrieval and reranking improve retrieval performance and answer quality compared with traditional vector-based RAG.

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| LangChain | RAG pipeline and document processing |
| Ollama | Local LLM and embedding model execution |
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
- Python 3.10 or later (a compatible Python version is recommended)
- Ollama installed and running
- Internet connection for initial package and model downloads
- Sufficient RAM and disk space for the selected models

## 4. Installation and Setup

### Step 1: Clone or Download the Project

Download the project repository and open the `LAB5_RAG_Application` folder in Visual Studio Code.

### Step 2: Create a Virtual Environment

Open the VS Code terminal and execute:

```bash
python -m venv venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

### Step 4: Install and Configure Ollama

Install Ollama from:

https://ollama.com/

Download the required models:

```bash
ollama pull llama3.2
ollama pull qwen3-embedding:0.6b
```

Make sure Ollama is running before starting the application.

### Step 5: Run the Application

From the project root directory, execute:

```bash
streamlit run app.py
```

The application will open in your default web browser. If it does not open automatically, visit:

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
8. Generate a grounded answer with source references.

### 5.4 Comparison and Retrieval Inspection

The application also provides:

- Basic RAG and Enhanced RAG selection.
- Side-by-side comparison of both retrieval methods.
- Retrieval rankings and scores.
- BM25 and vector retrieval information.
- RRF and reranking scores.
- Retrieved document passages.
- Source document and page references.

## 6. Evaluation

The evaluation folder contains the evaluation questions and experimental results used to compare Basic RAG and Enhanced RAG.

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

The comparison results and visualisations are generated using the evaluation scripts.

## 7. Project Structure

```text
LAB5_RAG_Application/
│
├── app.py
├── app_backup.py
├── ingest.py
├── rag_pipeline.py
├── enhanced_rag_pipeline.py
├── hybrid_retrieval.py
├── reranker.py
├── evaluation.py
├── evaluation_enhanced.py
├── compare_results.py
├── draft_questions.py
├── merge_questions.py
├── test_embedding.py
│
├── requirements.txt
│
├── documents/
│
├── chroma_db/
│
├── evaluation/
│   ├── evaluation_questions.csv
│   ├── baseline_results.csv
│   ├── enhanced_results.csv
│   ├── comparison_summary.csv
│   ├── comparison_summary.md
│   └── comparison_chart.png
│
└── README.md
```

*Note: The evaluation folder may contain additional datasets and result files. The ChromaDB folder stores the local vector database.*

## 8. Running the Application

Ensure that:

- The virtual environment is activated.
- Ollama is running.
- The required Ollama models are available.
- Python dependencies are installed.

Then run:

```bash
streamlit run app.py
```

Upload PDF documents through the application and select either Basic RAG or Enhanced RAG to ask questions about the available documents.

## 9. Group 1 – Hybrid Retrieval and Reranking

This project implements the Group 1 enhancement:

**Hybrid Retrieval and Reranking**

The enhanced architecture combines keyword-based and semantic retrieval to improve the relevance of retrieved document chunks. Reciprocal Rank Fusion combines the rankings, while Cross-Encoder reranking improves the final ordering of retrieved passages.

The performance of the enhanced approach is evaluated against the Basic RAG baseline using the same evaluation questions and experimental metrics.

## 10. Project Purpose

This project demonstrates the implementation and evaluation of advanced RAG retrieval techniques for a university knowledge assistant. It investigates the benefits and computational trade-offs of hybrid retrieval and reranking compared with traditional dense vector retrieval.
