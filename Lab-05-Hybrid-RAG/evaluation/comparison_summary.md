# RAG SYSTEM COMPARISON REPORT

## Overall comparison
| System | Questions | Answerable questions | Unanswerable questions | Recall@5 | MRR | Answer correctness | Abstention accuracy | Wrongly refused | Retrieval time - all (s) | Total time - all (s) | Retrieval time - answerable (s) | Total time - answerable (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Basic RAG (vector only) | 28 | 22 | 6 | 0.909 | 0.661 | 0.614 | 1.000 | 7/22 | 0.519 | 32.107 | 0.582 | 33.477 |
| Enhanced RAG (hybrid + rerank) | 28 | 22 | 6 | 0.955 | 0.752 | - | - | 4/22 | 1.428 | 28.903 | 1.481 | 31.105 |

## Results by question type (answerable questions)
| Question type | System | Questions | Recall@5 | MRR | Answer correctness |
|---|---|---|---|---|---|
| factual | Basic RAG (vector only) | 17 | 0.882 | 0.609 | 0.618 |
| paraphrase | Basic RAG (vector only) | 5 | 1.000 | 0.840 | 0.600 |
| factual | Enhanced RAG (hybrid + rerank) | 17 | 0.941 | 0.718 | - |
| paraphrase | Enhanced RAG (hybrid + rerank) | 5 | 1.000 | 0.867 | - |

## Retrieval stage ablation (Enhanced run)
| Retrieval stage | Recall@5 | MRR |
|---|---|---|
| BM25 only | 0.909 | 0.719 |
| Vector only (baseline) | 0.909 | 0.661 |
| Hybrid + RRF | 0.955 | 0.739 |
| Hybrid + RRF + rerank | 0.955 | 0.752 |

## Questions where answer correctness differs
No differences found between the available scores.

## Evaluation notes
- Recall@5 measures whether the annotated relevant document/page appears in the top five retrieved results.
- MRR measures the reciprocal rank of the first relevant document/page.
- Answer correctness is based on manually assigned scores.
- Latency is reported separately for all questions and answerable questions.
- The retrieval stage ablation compares the four stages recorded during the enhanced evaluation run.