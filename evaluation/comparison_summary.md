## Overall comparison
| System | Questions | Recall@5 | MRR | Answer correctness | Abstention accuracy | Wrongly refused | Retrieval time (s) | Total time (s) |
|---|---|---|---|---|---|---|---|---|
| Basic RAG (vector only) | 28 | 0.909 | 0.661 | 0.614 | 1.000 | 7/22 | 0.519 | 32.107 |
| Enhanced RAG (hybrid + rerank) | 28 | 1.000 | 0.797 | 0.659 | 1.000 | 3/22 | 2.194 | 37.365 |

## Results by question type (answerable questions)
| Question type | System | Questions | Recall@5 | MRR | Answer correctness |
|---|---|---|---|---|---|
| factual | Basic RAG (vector only) | 17 | 0.882 | 0.609 | 0.618 |
| paraphrase | Basic RAG (vector only) | 5 | 1.000 | 0.840 | 0.600 |
| factual | Enhanced RAG (hybrid + rerank) | 17 | 1.000 | 0.776 | 0.676 |
| paraphrase | Enhanced RAG (hybrid + rerank) | 5 | 1.000 | 0.867 | 0.600 |

## Retrieval stage ablation (Enhanced run)
| Retrieval stage | Recall@5 | MRR |
|---|---|---|
| BM25 only | 0.909 | 0.719 |
| Vector only (baseline) | 0.909 | 0.661 |
| Hybrid + RRF | 0.955 | 0.739 |
| Hybrid + RRF + rerank | 1.000 | 0.797 |

## Questions where answer correctness differs
| question_id | question | Baseline score | Enhanced score |
|---|---|---|---|
| Q002 | How should laboratory activities be documented in the GitHub repositor | 1.000 | 0.500 |
| Q013 | What should be included in each lab folder? | 1.000 | 0.500 |
| Q022 | In the assessment criteria, what is the primary criterion used to asse | 0.000 | 1.000 |
| Q024 | What percentage of the assessment is comprised of an Examination (E1)  | 0.000 | 1.000 |