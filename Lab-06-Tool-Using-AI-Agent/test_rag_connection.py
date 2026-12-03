
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

CHROMA_FOLDER = r"C:\Users\user\LAB5_RAG_Application\chroma_db"
COLLECTION_NAME = "university_documents"

print("Connecting to the Lab 5 ChromaDB...")

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=CHROMA_FOLDER,
    embedding_function=embeddings
)

print("Connected successfully!")

print("\nChecking stored documents...")

results = vectorstore.similarity_search(
    "university information",
    k=3
)

if results:
    print(f"\nRetrieved {len(results)} document chunks:\n")

    for index, document in enumerate(results, start=1):
        print(f"--- Result {index} ---")
        print("Source:", document.metadata.get("source", "Unknown"))
        print("Content:", document.page_content[:300])
        print()
else:
    print("No documents were retrieved.")

print("RAG connection test completed.")
