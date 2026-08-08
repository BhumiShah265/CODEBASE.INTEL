# Codebase Intelligence — Architecture Documentation

## Core Architectural Differentiator
Unlike generic RAG wrappers or simple code search tools, **Codebase Intelligence** builds a deep structural + semantic understanding of software repositories by combining static AST parsing, SQLite relational indexing, directed code dependency graphs, hybrid vector search, and grounded LLM reasoning.

```mermaid
graph TD
    A[GitHub Repository URL] --> B[Repository Ingestion & Workspace Isolation]
    B --> C[Repository Scanner & File Filter]
    C --> D[AST Parser & Symbol Extraction]
    D --> E[SQLite Structural Indexer]
    D --> F[Code Dependency Graph Builder]
    D --> G[Code-Aware Structural Chunker]
    G --> H[Vector Store & Semantic Index]
    E --> I[Hybrid Retrieval Engine]
    F --> I
    H --> I
    I --> J[Context Builder & Citation Manifest]
    J --> K[Grounded LLM Reasoning Engine]
    K --> L[Developer Dashboard & Q&A]
```

## System Pipeline Components

1. **Repository Ingestion (`app/ingestion.py`)**:
   - Validates GitHub HTTPS and SSH repository URLs.
   - Clones target repository into an isolated, sandboxed workspace directory.
   - Generates unique repository IDs via cryptographic hashing.

2. **Repository Scanner (`app/scanner.py`)**:
   - Recursively traverses repository files while enforcing directory exclusion rules (`.git`, `node_modules`, `.venv`, `__pycache__`, `dist`).
   - Filters source files, checks file size safety thresholds, and avoids dangerous symlinks.

3. **AST Code Parser (`app/parser.py`)**:
   - Parses source code into Abstract Syntax Trees using Python's `ast` module.
   - Extracts detailed symbol definitions (`function`, `method`, `class`), line ranges (`start_line`, `end_line`), docstrings, parent classes, import statements, and function calls.

4. **Structural SQLite Indexer (`app/indexer.py`)**:
   - Persists files, symbols, imports, and calls in a relational SQLite schema.
   - Enables exact zero-hallucination structural queries (e.g. "Find definition of `authenticate`", "Who calls `get_db`").

5. **Code Dependency Graph (`app/graph.py`)**:
   - Constructs a directed graph of relationships (`CALLS`, `IMPORTS`, `INHERITS`, `CONTAINS`).
   - Supports execution path tracing (DFS) and impact analysis for upstream callers and dependent modules.

6. **Code-Aware Structural Chunker (`app/chunker.py`)**:
   - Splits code strictly along AST symbol boundaries rather than arbitrary token offsets.
   - Attaches complete symbol metadata (`file_path`, `symbol_name`, `symbol_type`, `parent_class`, `line_numbers`) to every chunk.

7. **Vector Store (`app/vector_store.py`)**:
   - Sub-tokenizes code identifiers (`camelCase`, `snake_case`) and computes TF-IDF term vector representations.
   - Performs cosine similarity matching for conceptual semantic queries.

8. **Security Scanner (`app/security.py`)**:
   - Scans code chunks for secrets (AWS keys, GitHub tokens, API keys, RSA private keys) and redacts them prior to embedding or LLM transmission.
   - Enforces workspace path safety checks to prevent path traversal attacks.

9. **Hybrid Retrieval Engine (`app/retrieval.py`)**:
   - Fuses exact symbol lookup, graph call traversal, and vector similarity search scores into a unified ranked result set.

10. **Context Builder & LLM Reasoning (`app/context_builder.py`, `app/llm.py`)**:
    - Constructs context windows with explicit line range headers (`auth.py:42-68`).
    - Enforces grounded reasoning rules ensuring answers cite verifiable code evidence.
