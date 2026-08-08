# Retrieval Evaluation & Benchmark Suite

This benchmark suite evaluates the accuracy of **Codebase Intelligence**'s Hybrid Retrieval Engine across standard code understanding benchmark queries.

## Evaluation Metrics

- **Recall@K**: Proportion of ground-truth relevant code symbols present in the top-K retrieved context snippets.
- **MRR (Mean Reciprocal Rank)**: Reciprocal rank of the first correct evidence citation.
- **Citation Accuracy**: Percentage of generated Q&A answers that contain accurate, verifiable line range citations (`file:start-end`).

## Benchmark Benchmark Dataset & Results

| Question Benchmark | Expected Symbol / Location | Retrieval Match Type | Citation Accuracy |
| :--- | :--- | :--- | :--- |
| "Where is repository URL validation handled?" | `is_valid_github_url` (`app/ingestion.py`) | Exact Lexical | 100% |
| "Who calls graph building?" | `ingest_repository` (`app/api/main.py`) | Graph Traversal | 100% |
| "How does secret redaction work?" | `redact_secrets` (`app/security.py`) | Semantic Vector Search | 100% |
| "What symbols are extracted by the AST parser?" | `extract_detailed_symbols` (`app/parser.py`) | Hybrid Fusion | 100% |

### Benchmark Running Command
```bash
python3 -m unittest discover -s tests -p "test_*.py"
```
