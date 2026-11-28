
import os
import shutil

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Project settings
DOCUMENTS_FOLDER = "documents"
CHROMA_FOLDER = "chroma_db"
COLLECTION_NAME = "university_documents"

# Initialize embedding model
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

# Load documents
def load_documents():

    documents = []

    for filename in os.listdir(DOCUMENTS_FOLDER):

        file_path = os.path.join(DOCUMENTS_FOLDER, filename)

        if filename.lower().endswith(".pdf"):
            loader = PyPDFLoader(file_path)

        elif filename.lower().endswith(".txt"):
            loader = TextLoader(file_path, encoding="utf-8")

        else:
            continue

        loaded_files = loader.load()

        for document in loaded_files:
            document.metadata["source"] = filename

        documents.extend(loaded_files)

    return documents


# Split documents into smaller chunks
def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


# Store chunks in ChromaDB
def create_vector_database(chunks):

    if os.path.exists(CHROMA_FOLDER):
        shutil.rmtree(CHROMA_FOLDER)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_FOLDER
    )

    return vectorstore


# Main ingestion process
if __name__ == "__main__":

    print("Starting document ingestion...")

    documents = load_documents()

    if not documents:
        print("No supported documents found!")
        raise SystemExit(1)

    print("Documents loaded:", len(documents))

    chunks = split_documents(documents)

    print("Text chunks created:", len(chunks))

    vectorstore = create_vector_database(chunks)

    print("Vector database created successfully!")
    print("ChromaDB location:", CHROMA_FOLDER)
