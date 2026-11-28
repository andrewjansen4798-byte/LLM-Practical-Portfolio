
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# Configuration
CHROMA_FOLDER = "chroma_db"
COLLECTION_NAME = "university_documents"

# Initialize embedding model
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

# Connect to existing ChromaDB
vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=CHROMA_FOLDER,
    embedding_function=embeddings
)

# Initialize language model
llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

# Prompt template
prompt = ChatPromptTemplate.from_template("""
You are a helpful university knowledge assistant.

Answer the user's question using ONLY the provided context.

If the answer is not available in the context, clearly say:
"I could not find this information in the available documents."

Do not invent information.

Context:
{context}

Question:
{question}

Answer:
""")

# RAG question-answering function
def ask_question(question):

    # Retrieve relevant document chunks
    retrieved_docs = vectorstore.similarity_search(
        question,
        k=3
    )

    # Combine retrieved text
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Generate answer
    formatted_prompt = prompt.format(
        context=context,
        question=question
    )

    response = llm.invoke(formatted_prompt)

    return response.content, retrieved_docs


# Test the RAG pipeline
if __name__ == "__main__":

    print("\nUniversity RAG Assistant")
    print("-----------------------")

    while True:

        question = input("\nEnter your question (or type 'exit'): ")

        if question.lower() == "exit":
            break

        answer, sources = ask_question(question)

        print("\nAnswer:")
        print(answer)

        print("\nRetrieved Sources:")

        for source in sources:
            print(source.metadata)
