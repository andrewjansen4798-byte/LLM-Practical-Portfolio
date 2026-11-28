from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = BASE_DIR / "evaluation"

BASELINE_FILE = EVALUATION_DIR / "baseline_results.csv"
ENHANCED_FILE = EVALUATION_DIR / "enhanced_results.csv"
QUESTIONS_FILE = EVALUATION_DIR / "evaluation_questions.csv"

OUTPUT_MARKDOWN = EVALUATION_DIR / "comparison_summary.md"
OUTPUT_CSV = EVALUATION_DIR / "comparison_summary.csv"
OUTPUT_CHART = EVALUATION_DIR / "comparison_chart.png"

BASELINE_NAME = "Basic RAG (vector only)"
ENHANCED_NAME = "Enhanced RAG (hybrid + rerank)"

NUMERIC_COLUMNS = [
    "recall_at_5",
    "reciprocal_rank",
    "retrieval_time_seconds",
    "total_time_seconds",
    "answer_correctness",
]


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_results(path, question_types):

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")

    # remove stray spaces such as "Q029 " in question IDs
    df["question_id"] = df["question_id"].astype(str).str.strip()

    df["answerable"] = df["answerable"].astype(str).str.upper().eq("TRUE")

    stage_columns = [
        column for column in df.columns
        if column.startswith(("recall_at_5_", "rr_"))
    ]

    for column in NUMERIC_COLUMNS + stage_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    missing = df[df["answer_correctness"].isna()]["question_id"].tolist()

    if missing:
        print(f"WARNING: {path.name} has no answer_correctness for: {missing}")

    return df.merge(question_types, on="question_id", how="left")


question_types = pd.read_csv(QUESTIONS_FILE, encoding="utf-8-sig")
question_types["question_id"] = question_types["question_id"].astype(str).str.strip()
question_types = question_types[["question_id", "question_type"]]

baseline = load_results(BASELINE_FILE, question_types)
enhanced = load_results(ENHANCED_FILE, question_types)


# --------------------------------------------------
# 3. SUMMARY FUNCTIONS
# --------------------------------------------------

def summarise(df, name):

    answerable = df[df["answerable"]]
    unanswerable = df[~df["answerable"]]

    wrongly_refused = answerable["generated_answer"].astype(str).str.contains(
        "could not find", case=False
    ).sum()

    return {
        "System": name,
        "Questions": len(df),
        "Recall@5": answerable["recall_at_5"].mean(),
        "MRR": answerable["reciprocal_rank"].mean(),
        "Answer correctness": answerable["answer_correctness"].mean(),
        "Abstention accuracy": unanswerable["answer_correctness"].mean(),
        "Wrongly refused": f"{wrongly_refused}/{len(answerable)}",
        "Retrieval time (s)": df["retrieval_time_seconds"].mean(),
        "Total time (s)": df["total_time_seconds"].mean(),
    }


def summarise_by_type(df, name):

    rows = []

    for question_type in ["factual", "paraphrase"]:

        subset = df[df["answerable"] & (df["question_type"] == question_type)]

        if subset.empty:
            continue

        rows.append({
            "Question type": question_type,
            "System": name,
            "Questions": len(subset),
            "Recall@5": subset["recall_at_5"].mean(),
            "MRR": subset["reciprocal_rank"].mean(),
            "Answer correctness": subset["answer_correctness"].mean(),
        })

    return rows


def stage_table(df):

    answerable = df[df["answerable"]]

    stages = [
        ("BM25 only", "bm25"),
        ("Vector only (baseline)", "vector"),
        ("Hybrid + RRF", "rrf"),
        ("Hybrid + RRF + rerank", "reranked"),
    ]

    rows = []

    for label, key in stages:

        recall_column = f"recall_at_5_{key}"
        rr_column = f"rr_{key}"

        if recall_column in answerable.columns:
            rows.append({
                "Retrieval stage": label,
                "Recall@5": answerable[recall_column].mean(),
                "MRR": answerable[rr_column].mean(),
            })

    return pd.DataFrame(rows)


def to_markdown(df):

    def fmt(value):
        if isinstance(value, float):
            return "-" if pd.isna(value) else f"{value:.3f}"
        return str(value)

    header = "| " + " | ".join(map(str, df.columns)) + " |"
    divider = "|" + "|".join("---" for _ in df.columns) + "|"

    body = [
        "| " + " | ".join(fmt(value) for value in row) + " |"
        for row in df.itertuples(index=False)
    ]

    return "\n".join([header, divider, *body])


# --------------------------------------------------
# 4. BUILD TABLES
# --------------------------------------------------

overall = pd.DataFrame([
    summarise(baseline, BASELINE_NAME),
    summarise(enhanced, ENHANCED_NAME),
])

by_type = pd.DataFrame(
    summarise_by_type(baseline, BASELINE_NAME)
    + summarise_by_type(enhanced, ENHANCED_NAME)
)

stages = stage_table(enhanced)

# questions where the two systems differ in answer correctness
merged = baseline[["question_id", "question", "answer_correctness"]].merge(
    enhanced[["question_id", "answer_correctness"]],
    on="question_id",
    suffixes=(" baseline", " enhanced")
)

differences = merged[
    merged["answer_correctness baseline"] != merged["answer_correctness enhanced"]
].rename(columns={
    "answer_correctness baseline": "Baseline score",
    "answer_correctness enhanced": "Enhanced score",
})

differences["question"] = differences["question"].str.slice(0, 70)


# --------------------------------------------------
# 5. SAVE AND PRINT
# --------------------------------------------------

sections = [
    "## Overall comparison",
    to_markdown(overall),
    "\n## Results by question type (answerable questions)",
    to_markdown(by_type),
    "\n## Retrieval stage ablation (Enhanced run)",
    to_markdown(stages),
    "\n## Questions where answer correctness differs",
    to_markdown(differences) if not differences.empty else "No differences.",
]

report = "\n".join(sections)

OUTPUT_MARKDOWN.write_text(report, encoding="utf-8")
overall.to_csv(OUTPUT_CSV, index=False)

print("\n" + report)
print("\nSaved:", OUTPUT_MARKDOWN.name, "and", OUTPUT_CSV.name)


# --------------------------------------------------
# 6. OPTIONAL CHART
# --------------------------------------------------

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("\nChart skipped. Install it with: pip install matplotlib")
else:
    metrics = ["Recall@5", "MRR", "Answer correctness", "Abstention accuracy"]

    baseline_values = overall.loc[0, metrics].astype(float).tolist()
    enhanced_values = overall.loc[1, metrics].astype(float).tolist()

    positions = range(len(metrics))
    width = 0.38

    figure, axis = plt.subplots(figsize=(9, 5))

    axis.bar([p - width / 2 for p in positions], baseline_values, width, label=BASELINE_NAME)
    axis.bar([p + width / 2 for p in positions], enhanced_values, width, label=ENHANCED_NAME)

    axis.set_xticks(list(positions))
    axis.set_xticklabels(metrics)
    axis.set_ylim(0, 1.1)
    axis.set_ylabel("Score")
    axis.set_title("Basic RAG vs Enhanced RAG")
    axis.legend()

    for index, (b, e) in enumerate(zip(baseline_values, enhanced_values)):
        axis.text(index - width / 2, b + 0.02, f"{b:.2f}", ha="center")
        axis.text(index + width / 2, e + 0.02, f"{e:.2f}", ha="center")

    figure.tight_layout()
    figure.savefig(OUTPUT_CHART, dpi=200)

    print("Chart saved:", OUTPUT_CHART.name)