
import requests

url = "http://localhost:11434/api/embed"

data = {
    "model": "qwen3-embedding:0.6b",
    "input": "RAG allows an AI model to answer questions using external documents."
}

response = requests.post(url, json=data)
result = response.json()

embedding = result["embeddings"][0]

print("Embedding generated successfully!")
print("Number of dimensions:", len(embedding))
print("First 10 values:", embedding[:10])
