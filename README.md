# Codebase Intelligence
> **Understand any codebase before you touch it.**
> A repository investigation engine combining static analysis,
> dependency graphs, hybrid retrieval, and grounded LLM reasoning.

---

## Key Differentiators
- **Static Code Analysis**: Native AST symbol extraction (`functions`, `classes`, `methods`, `imports`, `calls`, `line ranges`).
- **Relational SQLite Index**:Deterministic symbol and relationship querying that provides grounded structural evidence for LLM reasoning.
- **Code Dependency Graph**: Models static caller/callee relationships and supports dependency and impact analysis.
- **Code-Aware Structural Chunking**: Preserves full symbol metadata (`file_path`, `symbol_name`, `line_numbers`, `parent_class`).
- **Hybrid Retrieval**: Combines exact lexical matching, graph traversal, and vector similarity search.
- **Strict Security & Zero Execution**: Never executes repository code; automatically redacts secrets and sanitizes untrusted input.
- **Developer-First UI**: Information-dense dashboard designed with crisp typography and warm technical styling.

## Demo

### Repository Overview
<p align="center">
  <img src="docs/screenshots/overview.png" width="900">
</p>

### Grounded Q&A
<p align="center">
  <img src="docs/screenshots/qa.png" width="900">
</p>

### Code Dependency Graph
<p align="center">
  <img src="docs/screenshots/graph.png" width="900">
</p>

---

## Tech Stack
- **Backend:** Python, FastAPI
- **Code Analysis:** Python AST
- **Database:** SQLite
- **Retrieval:** Lexical + Vector + Graph Retrieval
- **LLM:** OpenRouter-compatible LLM API
- **Frontend:** React / Vite
- **Testing:** Python unittest

---

## Pipeline Architecture

```text
GitHub URL
→ Repository Ingestion & Workspace Isolation (app/ingestion.py)
→ Repository Scanning & File Limits (app/scanner.py)
→ AST Parsing & Symbol Extraction (app/parser.py)
→ SQLite Structural Indexer (app/indexer.py)
→ Code Dependency Graph (app/graph.py)
→ Code-Aware Structural Chunker (app/chunker.py)
→ Vector Store & Semantic Search (app/vector_store.py)
→ Hybrid Retrieval (app/retrieval.py)
→ Context Builder & Citation Manifest (app/context_builder.py)
→ Grounded LLM Q&A Engine (app/llm.py)
→ Developer Dashboard UI (frontend/)
```

### Why this architecture?
The system does not send an entire repository directly to an LLM.
Instead, it first builds deterministic structural representations of the repository, retrieves only relevant evidence, constructs a grounded context with source citations, and then asks the LLM to reason over that evidence.
This separates **code understanding and retrieval** from **language generation**, reducing unsupported answers and making responses traceable back to the source code.

---

## Quick Start

### 1. Run Backend Server
```bash
python3 -m uvicorn app.api.main:app --reload --port 8000
```

### 2. Run Frontend Dashboard
```bash
cd frontend
npm install
npm run dev
```
Open [http://localhost:3000](http://localhost:3000) in your browser.

### 3. Run Test Suite
```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

---

## Documentation Links
- [Architecture Overview](docs/architecture.md)
- [Security Model & Secret Redaction](docs/security.md)
- [Retrieval Benchmark & Evaluation](docs/evaluation.md)
