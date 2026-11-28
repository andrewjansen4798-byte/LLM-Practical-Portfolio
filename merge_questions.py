from pathlib import Path
import shutil

import pandas as pd


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = BASE_DIR / "evaluation"

QUESTIONS_FILE = EVALUATION_DIR / "evaluation_questions.csv"
DRAFT_FILE = EVALUATION_DIR / "draft_questions.csv"
BACKUP_FILE = EVALUATION_DIR / "evaluation_questions_original_backup.csv"

COLUMNS = [
    "question_id",
    "question",
    "reference_answer",
    "relevant_document",
    "relevant_page",
    "question_type",
]


# --------------------------------------------------
# 2. BACK UP THE ORIGINAL QUESTIONS (only once)
# --------------------------------------------------

if not DRAFT_FILE.exists():
    raise FileNotFoundError(f"Draft file not found: {DRAFT_FILE}")

if not BACKUP_FILE.exists():
    shutil.copy(QUESTIONS_FILE, BACKUP_FILE)
    print("Backup saved:", BACKUP_FILE.name)

# Always merge from the backup so running this script twice
# never adds the draft questions twice.
original = pd.read_csv(BACKUP_FILE, encoding="utf-8-sig")
draft = pd.read_csv(DRAFT_FILE, encoding="utf-8-sig")


# --------------------------------------------------
# 3. ADD question_type TO THE ORIGINAL QUESTIONS
# --------------------------------------------------

if "question_type" not in original.columns:

    has_document = original["relevant_document"].notna() & (
        original["relevant_document"].astype(str).str.strip() != ""
    )

    original["question_type"] = has_document.map(
        {True: "factual", False: "unanswerable"}
    )


# --------------------------------------------------
# 4. MERGE AND CHECK
# --------------------------------------------------

merged = pd.concat(
    [original[COLUMNS], draft[COLUMNS]],
    ignore_index=True
)

merged["relevant_page"] = pd.to_numeric(
    merged["relevant_page"],
    errors="coerce"
).astype("Int64")

duplicate_ids = merged[merged["question_id"].duplicated()]["question_id"].tolist()

if duplicate_ids:
    raise ValueError(f"Duplicate question IDs: {duplicate_ids}")

problems = []

for _, row in merged.iterrows():

    has_document = pd.notna(row["relevant_document"]) and str(row["relevant_document"]).strip() != ""
    has_page = pd.notna(row["relevant_page"])

    if row["question_type"] == "unanswerable":
        if has_document or has_page:
            problems.append(f"{row['question_id']}: unanswerable but has a document/page")
    else:
        if not has_document or not has_page:
            problems.append(f"{row['question_id']}: answerable but document/page is missing")

    if pd.isna(row["reference_answer"]) or str(row["reference_answer"]).strip() == "":
        problems.append(f"{row['question_id']}: reference answer is empty")

if problems:
    print("\nPlease fix these rows in draft_questions.csv, then run again:")
    for problem in problems:
        print(" -", problem)
    raise SystemExit(1)


# --------------------------------------------------
# 5. SAVE
# --------------------------------------------------

merged.to_csv(QUESTIONS_FILE, index=False, encoding="utf-8")

print(f"\nSaved {len(merged)} questions to: {QUESTIONS_FILE}")
print("\nQuestions per type:")
print(merged["question_type"].value_counts().to_string())