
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
# 2. HELPER FUNCTIONS
# --------------------------------------------------

def normalize_question_ids(series):
    """Remove whitespace and standardise question IDs."""

    return (
        series
        .astype(str)
        .str.replace(r"\s+", "", regex=True)
        .str.upper()
    )


def validate_unique_ids(df, name):
    """Check whether a dataset contains duplicate question IDs."""

    if df["question_id"].duplicated().any():

        duplicates = df.loc[
            df["question_id"].duplicated(keep=False),
            "question_id"
        ].unique().tolist()

        raise ValueError(
            f"Duplicate question IDs found in {name}: {duplicates}"
        )


# --------------------------------------------------
# 3. LOAD QUESTION TYPES
# --------------------------------------------------

if not QUESTIONS_FILE.exists():
    raise FileNotFoundError(
        f"Evaluation questions file not found: {QUESTIONS_FILE}"
    )

question_types = pd.read_csv(
    QUESTIONS_FILE,
    encoding="utf-8-sig"
)

required_question_columns = [
    "question_id",
    "question_type",
]

missing_question_columns = [
    column for column in required_question_columns
    if column not in question_types.columns
]

if missing_question_columns:
    raise ValueError(
        f"Missing columns in evaluation_questions.csv: "
        f"{missing_question_columns}"
    )

question_types["question_id"] = normalize_question_ids(
    question_types["question_id"]
)

question_types["question_type"] = (
    question_types["question_type"]
    .astype(str)
    .str.strip()
    .str.lower()
)

validate_unique_ids(
    question_types,
    "evaluation_questions.csv"
)

question_types = question_types[
    ["question_id", "question_type"]
]


# --------------------------------------------------
# 4. LOAD EVALUATION RESULTS
# --------------------------------------------------

def load_results(path, question_types, name):

    if not path.exists():
        raise FileNotFoundError(
            f"Results file not found: {path}"
        )

    df = pd.read_csv(
        path,
        encoding="utf-8-sig"
    )

    required_columns = [
        "question_id",
        "question",
        "generated_answer",
        "answerable",
        "answer_correctness",
        "recall_at_5",
        "reciprocal_rank",
        "retrieval_time_seconds",
        "total_time_seconds",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {path.name}: {missing_columns}"
        )

    # Normalise IDs.
    df["question_id"] = normalize_question_ids(
        df["question_id"]
    )

    # Check duplicate IDs.
    validate_unique_ids(df, path.name)

    # Convert answerable values into proper Boolean values.
    df["answerable"] = (
        df["answerable"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    # Convert numerical columns.
    stage_columns = [
        column for column in df.columns
        if column.startswith(("recall_at_5_", "rr_"))
    ]

    for column in NUMERIC_COLUMNS + stage_columns:

        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # Warn about missing correctness scores.
    missing_scores = df[
        df["answer_correctness"].isna()
    ]["question_id"].tolist()

    if missing_scores:
        print(
            f"\nWARNING: {path.name} has missing "
            f"answer_correctness scores:"
        )
        print(missing_scores)

    # Attach question types.
    df = df.merge(
        question_types,
        on="question_id",
        how="left",
        validate="one_to_one"
    )

    # Check whether every result has a question type.
    missing_types = df[
        df["question_type"].isna()
    ]["question_id"].tolist()

    if missing_types:
        raise ValueError(
            f"{name} results contain question IDs "
            f"without a question type: {missing_types}"
        )

    return df


print("Loading evaluation results...")

baseline = load_results(
    BASELINE_FILE,
    question_types,
    "Baseline"
)

enhanced = load_results(
    ENHANCED_FILE,
    question_types,
    "Enhanced"
)

# Check that both systems evaluated the same questions.
if set(baseline["question_id"]) != set(enhanced["question_id"]):

    baseline_ids = set(baseline["question_id"])
    enhanced_ids = set(enhanced["question_id"])

    raise ValueError(
        "Baseline and enhanced results do not contain "
        "the same question IDs.\n"
        f"Missing from enhanced: {sorted(baseline_ids - enhanced_ids)}\n"
        f"Missing from baseline: {sorted(enhanced_ids - baseline_ids)}"
    )

# Ensure both systems use the same answerability labels.
answerability_check = baseline[
    ["question_id", "answerable"]
].merge(
    enhanced[["question_id", "answerable"]],
    on="question_id",
    suffixes=("_baseline", "_enhanced"),
    validate="one_to_one"
)

if (
    answerability_check["answerable_baseline"]
    != answerability_check["answerable_enhanced"]
).any():

    raise ValueError(
        "Baseline and enhanced results have inconsistent "
        "answerability labels."
    )

print("Baseline and enhanced results loaded successfully.")
print("Total questions:", len(baseline))


# --------------------------------------------------
# 5. SUMMARY FUNCTIONS
# --------------------------------------------------

def summarise(df, name):

    answerable = df[df["answerable"]]
    unanswerable = df[~df["answerable"]]

    # Count answerable questions incorrectly refused.
    wrongly_refused = answerable[
        answerable["generated_answer"]
        .fillna("")
        .astype(str)
        .str.contains(
            "could not find",
            case=False,
            regex=False
        )
    ].shape[0]

    return {
        "System": name,
        "Questions": len(df),
        "Answerable questions": len(answerable),
        "Unanswerable questions": len(unanswerable),

        "Recall@5": answerable["recall_at_5"].mean(),
        "MRR": answerable["reciprocal_rank"].mean(),

        "Answer correctness": (
            answerable["answer_correctness"].mean()
        ),

        "Abstention accuracy": (
            unanswerable["answer_correctness"].mean()
        ),

        "Wrongly refused": (
            f"{wrongly_refused}/{len(answerable)}"
        ),

        # Latency across the complete evaluation dataset.
        "Retrieval time - all (s)": (
            df["retrieval_time_seconds"].mean()
        ),

        "Total time - all (s)": (
            df["total_time_seconds"].mean()
        ),

        # Latency for answerable questions only.
        "Retrieval time - answerable (s)": (
            answerable["retrieval_time_seconds"].mean()
        ),

        "Total time - answerable (s)": (
            answerable["total_time_seconds"].mean()
        ),
    }


def summarise_by_type(df, name):

    rows = []

    for question_type in ["factual", "paraphrase"]:

        subset = df[
            df["answerable"]
            & (df["question_type"] == question_type)
        ]

        if subset.empty:
            continue

        rows.append({
            "Question type": question_type,
            "System": name,
            "Questions": len(subset),

            "Recall@5": subset["recall_at_5"].mean(),

            "MRR": subset["reciprocal_rank"].mean(),

            "Answer correctness": (
                subset["answer_correctness"].mean()
            ),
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

        if (
            recall_column in answerable.columns
            and rr_column in answerable.columns
        ):

            rows.append({
                "Retrieval stage": label,

                "Recall@5": (
                    answerable[recall_column].mean()
                ),

                "MRR": (
                    answerable[rr_column].mean()
                ),
            })

    return pd.DataFrame(rows)


def to_markdown(df):

    def fmt(value):

        if pd.isna(value):
            return "-"

        if isinstance(value, (float, int)):

            if isinstance(value, float):
                return f"{value:.3f}"

            return str(value)

        return str(value)

    header = "| " + " | ".join(map(str, df.columns)) + " |"

    divider = (
        "|"
        + "|".join("---" for _ in df.columns)
        + "|"
    )

    body = [
        "| "
        + " | ".join(fmt(value) for value in row)
        + " |"
        for row in df.itertuples(index=False, name=None)
    ]

    return "\n".join([
        header,
        divider,
        *body
    ])


# --------------------------------------------------
# 6. BUILD COMPARISON TABLES
# --------------------------------------------------

print("\nCalculating comparison metrics...")

# Overall comparison.
overall = pd.DataFrame([
    summarise(baseline, BASELINE_NAME),
    summarise(enhanced, ENHANCED_NAME),
])

# Results by question type.
by_type = pd.DataFrame(
    summarise_by_type(baseline, BASELINE_NAME)
    + summarise_by_type(enhanced, ENHANCED_NAME)
)

# Retrieval stage ablation.
stages = stage_table(enhanced)


# --------------------------------------------------
# 7. COMPARE ANSWER CORRECTNESS
# --------------------------------------------------

merged = baseline[
    ["question_id", "question", "answer_correctness"]
].merge(
    enhanced[
        ["question_id", "answer_correctness"]
    ],
    on="question_id",
    suffixes=(" baseline", " enhanced"),
    validate="one_to_one"
)

# Only compare questions with scores from both systems.
differences = merged[
    merged["answer_correctness baseline"].notna()
    & merged["answer_correctness enhanced"].notna()
    & (
        merged["answer_correctness baseline"]
        != merged["answer_correctness enhanced"]
    )
].copy()

differences = differences.rename(columns={
    "answer_correctness baseline": "Baseline score",
    "answer_correctness enhanced": "Enhanced score",
})

differences["question"] = (
    differences["question"]
    .astype(str)
    .str.slice(0, 70)
)


# --------------------------------------------------
# 8. GENERATE COMPARISON REPORT
# --------------------------------------------------

sections = [

    "# RAG SYSTEM COMPARISON REPORT",

    "\n## Overall comparison",

    to_markdown(overall),

    "\n## Results by question type (answerable questions)",

    to_markdown(by_type),

    "\n## Retrieval stage ablation (Enhanced run)",

    to_markdown(stages),

    "\n## Questions where answer correctness differs",

    (
        to_markdown(
            differences[
                [
                    "question_id",
                    "question",
                    "Baseline score",
                    "Enhanced score",
                ]
            ]
        )
        if not differences.empty
        else "No differences found between the available scores."
    ),

    "\n## Evaluation notes",

    (
        "- Recall@5 measures whether the annotated relevant "
        "document/page appears in the top five retrieved results.\n"
        "- MRR measures the reciprocal rank of the first relevant "
        "document/page.\n"
        "- Answer correctness is based on manually assigned scores.\n"
        "- Latency is reported separately for all questions and "
        "answerable questions.\n"
        "- The retrieval stage ablation compares the four stages "
        "recorded during the enhanced evaluation run."
    ),
]

report = "\n".join(sections)

# Save Markdown report.
OUTPUT_MARKDOWN.write_text(
    report,
    encoding="utf-8"
)

# Save overall comparison CSV.
overall.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\n" + report)

print("\nSaved:", OUTPUT_MARKDOWN.name)
print("Saved:", OUTPUT_CSV.name)


# --------------------------------------------------
# 9. GENERATE COMPARISON CHART
# --------------------------------------------------

try:
    import matplotlib.pyplot as plt

except ImportError:

    print(
        "\nChart skipped. Install matplotlib using:"
        "\npip install matplotlib"
    )

else:

    metrics = [
        "Recall@5",
        "MRR",
        "Answer correctness",
        "Abstention accuracy",
    ]

    baseline_values = (
        overall.loc[0, metrics]
        .astype(float)
        .tolist()
    )

    enhanced_values = (
        overall.loc[1, metrics]
        .astype(float)
        .tolist()
    )

    positions = range(len(metrics))
    width = 0.38

    figure, axis = plt.subplots(
        figsize=(10, 5)
    )

    axis.bar(
        [p - width / 2 for p in positions],
        baseline_values,
        width,
        label=BASELINE_NAME
    )

    axis.bar(
        [p + width / 2 for p in positions],
        enhanced_values,
        width,
        label=ENHANCED_NAME
    )

    axis.set_xticks(list(positions))

    axis.set_xticklabels(
        metrics,
        rotation=10
    )

    axis.set_ylim(0, 1.1)

    axis.set_ylabel("Score")

    axis.set_title(
        "Basic RAG vs Enhanced RAG"
    )

    axis.legend()

    # Display values above bars.
    for index, (b, e) in enumerate(
        zip(baseline_values, enhanced_values)
    ):

        if pd.notna(b):
            axis.text(
                index - width / 2,
                b + 0.02,
                f"{b:.2f}",
                ha="center"
            )

        if pd.notna(e):
            axis.text(
                index + width / 2,
                e + 0.02,
                f"{e:.2f}",
                ha="center"
            )

    figure.tight_layout()

    figure.savefig(
        OUTPUT_CHART,
        dpi=200
    )

    plt.close(figure)

    print("Chart saved:", OUTPUT_CHART.name)


# --------------------------------------------------
# 10. COMPLETION MESSAGE
# --------------------------------------------------

print("\n==========================================")
print("COMPARISON COMPLETED SUCCESSFULLY")
print("==========================================")

print("\nGenerated files:")

print("-", OUTPUT_MARKDOWN)
print("-", OUTPUT_CSV)
print("-", OUTPUT_CHART)

print("\nTotal questions:", len(baseline))

print(
    "Answerable questions:",
    baseline["answerable"].sum()
)

print(
    "Unanswerable questions:",
    (~baseline["answerable"]).sum()
)
