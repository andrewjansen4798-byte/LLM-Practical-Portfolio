from collections import defaultdict
from itertools import zip_longest
from pathlib import Path
import json
import random
import re

import pandas as pd

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CHROMA_DIR = BASE_DIR / "chroma_db"
EXISTING_FILE = BASE_DIR / "evaluation" / "evaluation_questions.csv"
OUTPUT_FILE = BASE_DIR / "evaluation" / "draft_questions.csv"

COLLECTION_NAME = "university_documents"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2"

NUMBER_OF_QUESTIONS = 25
MIN_CHUNK_CHARACTERS = 400
RANDOM_SEED = 42


# --------------------------------------------------
# 2. LOAD CHUNKS FROM CHROMADB
# --------------------------------------------------

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=str(CHROMA_DIR),
    embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL),
)

data = vectorstore.get(include=["documents", "metadatas"])

chunks_by_source = defaultdict(list)

for text, metadata in zip(data["documents"], data["metadatas"]):

    metadata = metadata or {}

    if len(text) < MIN_CHUNK_CHARACTERS or metadata.get("page") is None:
        continue

    source = Path(str(metadata.get("source", ""))).name
    chunks_by_source[source].append((text, metadata))

if not chunks_by_source:
    raise SystemExit("No suitable chunks found in ChromaDB.")

# Shuffle each document's chunks, then alternate between documents
# so every PDF is covered.
rng = random.Random(RANDOM_SEED)

for items in chunks_by_source.values():
    rng.shuffle(items)

candidate_chunks = [
    item
    for group in zip_longest(*chunks_by_source.values())
    for item in group
    if item is not None
]


# --------------------------------------------------
# 3. NEXT QUESTION NUMBER
# --------------------------------------------------

next_number = 1

if EXISTING_FILE.exists():

    existing_ids = pd.read_csv(EXISTING_FILE)["question_id"].astype(str)

    numbers = [
        int(match.group(1))
        for question_id in existing_ids
        if (match := re.search(r"(\d+)", question_id))
    ]

    if numbers:
        next_number = max(numbers) + 1


# --------------------------------------------------
# 4. DRAFT QUESTIONS WITH LLAMA 3.2
# --------------------------------------------------

prompt = ChatPromptTemplate.from_template(
    """
Read this passage from a university document.

{passage}

Write ONE specific question that can be answered using only this passage,
and a short factual answer. Use the exact terminology from the passage.
Do not mention "the passage" or "the text".

Reply with ONLY JSON in this format:
{{"question": "...", "answer": "..."}}
"""
)

chain = prompt | ChatOllama(model=LLM_MODEL, temperature=0.3) | StrOutputParser()

rows = []
used_pages = set()

print(f"Drafting {NUMBER_OF_QUESTIONS} questions...\n")

for text, metadata in candidate_chunks:

    if len(rows) >= NUMBER_OF_QUESTIONS:
        break

    source = Path(str(metadata.get("source", ""))).name
    page = int(metadata["page"]) + 1

    # one question per page keeps the dataset varied
    if (source, page) in used_pages:
        continue

    raw = chain.invoke({"passage": text})

    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)

    try:
        item = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        continue

    question = str(item.get("question", "")).strip()
    answer = str(item.get("answer", "")).strip()

    if not question or not answer:
        continue

    used_pages.add((source, page))

    rows.append({
        "question_id": f"Q{next_number + len(rows):03d}",
        "question": question,
        "reference_answer": answer,
        "relevant_document": source,
        "relevant_page": page,
        "notes": "DRAFT - check against the PDF",
    })

    print(f"{len(rows)}/{NUMBER_OF_QUESTIONS}  {question}")


# --------------------------------------------------
# 5. SAVE
# --------------------------------------------------

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

pd.DataFrame(rows).to_csv(OUTPUT_FILE, index=False)

print(f"\nSaved {len(rows)} draft questions to: {OUTPUT_FILE}")
print("Check every question and answer against the PDF before using them.")