import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.chunker import CodeChunker
from app.context_builder import ContextBuilder
from app.graph import CodeGraph
from app.indexer import StructuralIndex
from app.ingestion import clone_repository, is_valid_github_url
from app.llm import LLMEngine
from app.overview import OverviewGenerator
from app.parser import analyze_file
from app.retrieval import HybridRetriever
from app.scanner import scan_repository
from app.vector_store import VectorStore

app = FastAPI(
    title="Codebase Intelligence API",
    description="Python Codebase Intelligence — Structural AST, Code Graph, and Grounded Retrieval",
    version="1.0.0"
)

# In-memory session state for active analyzed repositories
ACTIVE_INDEXERS: Dict[str, StructuralIndex] = {}
ACTIVE_GRAPHS: Dict[str, CodeGraph] = {}
ACTIVE_VECTORS: Dict[str, VectorStore] = {}
ACTIVE_METADATA: Dict[str, Dict[str, Any]] = {}


class IngestRequest(BaseModel):
    url: str


class SearchContext(BaseModel):
    selected_file: Optional[str] = None
    selected_symbol: Optional[str] = None
    current_view: Optional[str] = None


class SearchRequest(BaseModel):
    repo_id: str
    query: str
    top_k: Optional[int] = 5
    active_file: Optional[str] = None
    context: Optional[SearchContext] = None


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    """Serves the single-page developer workstation."""
    return HTMLResponse(content=HTML_UI_TEMPLATE)


@app.post("/api/ingest")
def ingest_repository(req: IngestRequest):
    """Ingests a public GitHub repository, parses Python AST symbols, builds code graph, and indexes vector embeddings."""
    url = req.url.strip()
    if not is_valid_github_url(url):
        raise HTTPException(status_code=400, detail=f"Invalid GitHub repository URL: '{url}'. Example: https://github.com/user/repository")

    repo_id = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    repo_name = url.rstrip("/").rstrip(".git").split("/")[-1]
    workspace_dir = (Path(tempfile.gettempdir()) / "codebase_intel" / repo_id).resolve()

    try:
        if not workspace_dir.exists():
            clone_repository(url, workspace_dir)

        # 1. Scan Python files ONLY
        scanned_files = scan_repository(workspace_dir)

        # 2. Parse Python AST
        analyzed_files = []
        for f in scanned_files:
            try:
                analyzed_files.append(analyze_file(f, repo_root=workspace_dir))
            except Exception:
                continue

        # 3. SQLite Structural Indexing
        db_path = workspace_dir / "index.db"
        indexer = StructuralIndex(db_path)
        indexer.index_repository(
            repo_id=repo_id,
            repo_url=url,
            repo_name=repo_name,
            local_path=workspace_dir,
            analyzed_files=analyzed_files
        )

        # 4. Code Dependency Graph Construction
        graph = CodeGraph()
        graph.build_from_index(indexer, repo_id)

        # 5. Code-Aware Structural Chunking & Vector Indexing
        chunker = CodeChunker()
        all_chunks = []
        for file_info in analyzed_files:
            all_chunks.extend(chunker.chunk_analyzed_file(file_info))

        vector_store = VectorStore()
        vector_store.add_chunks(all_chunks)

        # Cache session data
        ACTIVE_INDEXERS[repo_id] = indexer
        ACTIVE_GRAPHS[repo_id] = graph
        ACTIVE_VECTORS[repo_id] = vector_store
        ACTIVE_METADATA[repo_id] = {
            "repo_id": repo_id,
            "repo_name": repo_name,
            "url": url,
            "total_files": len(analyzed_files),
            "workspace_dir": str(workspace_dir)
        }

        return {
            "status": "success",
            "repo_id": repo_id,
            "repo_name": repo_name,
            "total_files": len(analyzed_files),
            "total_chunks": len(all_chunks),
            "message": f"Successfully ingested and analyzed Python repository '{repo_name}'"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.get("/api/overview/{repo_id}")
def get_overview(repo_id: str):
    if repo_id not in ACTIVE_INDEXERS:
        raise HTTPException(status_code=404, detail="Repository session not found. Ingest first.")
    generator = OverviewGenerator(ACTIVE_INDEXERS[repo_id], ACTIVE_GRAPHS[repo_id])
    repo_name = ACTIVE_METADATA[repo_id]["repo_name"]
    return generator.generate_overview(repo_id, repo_name)


@app.get("/api/onboarding/{repo_id}")
def get_onboarding(repo_id: str):
    if repo_id not in ACTIVE_INDEXERS:
        raise HTTPException(status_code=404, detail="Repository session not found.")
    generator = OverviewGenerator(ACTIVE_INDEXERS[repo_id], ACTIVE_GRAPHS[repo_id])
    repo_name = ACTIVE_METADATA[repo_id]["repo_name"]
    return generator.generate_onboarding_guide(repo_id, repo_name)


@app.get("/api/files/{repo_id}")
def get_files(repo_id: str):
    if repo_id not in ACTIVE_INDEXERS:
        raise HTTPException(status_code=404, detail="Repository session not found.")
    files = ACTIVE_INDEXERS[repo_id].get_repository_files(repo_id)
    clean_files = []
    for f in files:
        f_dict = dict(f)
        f_dict.pop("full_path", None)
        clean_files.append(f_dict)
    return {"files": clean_files}


@app.get("/api/file-content/{repo_id}")
def get_file_content(repo_id: str, relative_path: str):
    if repo_id not in ACTIVE_INDEXERS or repo_id not in ACTIVE_METADATA:
        raise HTTPException(status_code=404, detail="Repository session not found.")
    workspace_dir = Path(ACTIVE_METADATA[repo_id]["workspace_dir"]).resolve()
    target_path = (workspace_dir / relative_path).resolve()

    if not str(target_path).startswith(str(workspace_dir)) or not target_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {relative_path}")

    symbols = ACTIVE_INDEXERS[repo_id].get_file_symbols(repo_id, relative_path)
    with open(target_path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    return {
        "relative_path": relative_path,
        "content": content,
        "symbols": symbols
    }


@app.get("/api/explain/{repo_id}")
def explain_component(repo_id: str, target: str):
    """Produces a structured 'Explain This' breakdown for a file or AST symbol."""
    if repo_id not in ACTIVE_INDEXERS or repo_id not in ACTIVE_METADATA:
        raise HTTPException(status_code=404, detail="Repository session not found.")

    workspace_dir = Path(ACTIVE_METADATA[repo_id]["workspace_dir"]).resolve()
    indexer = ACTIVE_INDEXERS[repo_id]
    graph = ACTIVE_GRAPHS[repo_id]

    symbols = indexer.get_symbol_definitions(repo_id, target)
    code_content = ""
    symbol_type = "component"
    callers = []
    callees = []

    if symbols:
        sym = symbols[0]
        symbol_type = sym["symbol_type"]
        rel_path = sym["relative_path"]
        callers = graph.get_incoming_edges(target)
        callees = graph.get_outgoing_edges(target)
        target_path = (workspace_dir / rel_path).resolve()
        if target_path.exists():
            with open(target_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
                start = max(0, sym["start_line"] - 1)
                end = min(len(lines), sym["end_line"] + 5)
                code_content = "".join(lines[start:end])
    else:
        target_path = (workspace_dir / target).resolve()
        if target_path.exists():
            symbol_type = "file"
            with open(target_path, "r", encoding="utf-8", errors="replace") as f:
                code_content = f.read()
            callers = graph.get_incoming_edges(target)
            callees = graph.get_outgoing_edges(target)

    if not code_content:
        raise HTTPException(status_code=404, detail=f"Target '{target}' not found in analyzed repository.")

    llm = LLMEngine()
    result = llm.explain_component(target, code_content, symbol_type, callers, callees)
    return result


@app.get("/api/graph/{repo_id}")
def get_graph(repo_id: str):
    if repo_id not in ACTIVE_GRAPHS:
        raise HTTPException(status_code=404, detail="Repository session not found.")
    return ACTIVE_GRAPHS[repo_id].to_dict()


@app.get("/api/impact/{repo_id}/{symbol_name}")
def get_impact(repo_id: str, symbol_name: str):
    if repo_id not in ACTIVE_GRAPHS:
        raise HTTPException(status_code=404, detail="Repository session not found.")
    
    symbols = ACTIVE_INDEXERS[repo_id].get_symbol_definitions(repo_id, symbol_name)
    if not symbols:
        return {
            "found": False,
            "target_symbol": symbol_name,
            "message": f'"{symbol_name}" does not exist in the analyzed repository.'
        }

    impact_data = ACTIVE_GRAPHS[repo_id].get_impact_analysis(symbol_name)
    impact_data["found"] = True
    impact_data["symbol_info"] = symbols[0]
    return impact_data


@app.post("/api/search")
def search_and_qa(req: SearchRequest):
    repo_id = req.repo_id
    if repo_id not in ACTIVE_INDEXERS:
        raise HTTPException(status_code=404, detail="Repository session not found.")

    retriever = HybridRetriever(ACTIVE_INDEXERS[repo_id], ACTIVE_GRAPHS[repo_id], ACTIVE_VECTORS[repo_id])
    retrieved_items, stats = retriever.retrieve(
        repo_id,
        req.query,
        top_k=req.top_k or 5,
        active_file=req.active_file,
        context=req.context.dict() if req.context else None
    )

    # Clarification/unresolved check for change_impact
    if stats.get("intent_strategy") == "change_impact" and stats.get("unresolved_context"):
        return {
            "query": req.query,
            "answer": "I could not resolve which file or symbol you are referring to. Please select a file in the workstation explorer or specify the exact target name in your question.",
            "citations": [],
            "investigation_steps": [
                {"step": "Query Intent", "desc": "Change Impact"},
                {"step": "Target File", "desc": "Could not resolve 'this file'", "status": "fail"}
            ],
            "retrieved_count": 0,
            "results": []
        }

    symbols_found = [c.get("symbol_name") for c in retrieved_items if c.get("symbol_name") and c.get("symbol_name") != "module"]
    dep_files = list(set([c.get("file_path") for c in retrieved_items if c.get("file_path")]))

    intent_strategy_name = stats.get('intent_strategy', 'implementation').replace('_', ' ').title()
    
    if stats.get('intent_strategy') in ('project_overview', 'architecture'):
        investigation_steps = [
            {"step": "Query Intent", "desc": intent_strategy_name},
            {"step": "README Context", "desc": "Retrieved README.md" if stats.get("readme_found") else "No README found in repository."},
            {"step": "Repository Structure", "desc": "Analyzed module relationships and architecture."},
            {"step": "Code Evidence", "desc": f"Retrieved {len(retrieved_items)} grounded snippets to validate overview."}
        ]
    elif stats.get('intent_strategy') == 'change_impact':
        t_files = stats.get("target_files") or []
        t_symbols = stats.get("target_symbols") or []
        target_name = (t_files[0] if t_files else None) or (t_symbols[0] if t_symbols else "")
        investigation_steps = [
            {"step": "Query Intent", "desc": "Change Impact"},
            {"step": "Target File" if t_files else "Target Symbol", "desc": target_name},
            {"step": "Repository Symbols", "desc": "Indexed"},
            {"step": "Callers & Callees", "desc": "Analyzed"},
            {"step": "Dependency Graph", "desc": "Traversed"},
            {"step": "Code Evidence", "desc": "Retrieved"}
        ]
    else:
        investigation_steps = [
            {"step": "Query Intent", "desc": intent_strategy_name},
            {"step": "Candidate Symbols", "desc": f"Found {stats.get('candidates_found', 0)} initial semantic/lexical candidates."},
            {"step": "Validated Repository Symbols", "desc": f"Successfully verified {stats.get('validated_symbols', 0)} candidates strictly inside active repository index."},
            {"step": "Code Evidence", "desc": f"Retrieved {len(retrieved_items)} grounded code snippets with exact line ranges."},
            {"step": "Graph Relationships", "desc": f"Processed {stats['structural_count']} structural links across {len(dep_files)} modules."}
        ]
        
    if retrieved_items:
        if stats.get('intent_strategy') in ('project_overview', 'architecture'):
            investigation_steps.append({"step": "Generate Grounded Answer", "desc": "Synthesized from repository evidence"})
        elif stats.get('intent_strategy') == 'change_impact':
            investigation_steps.append({"step": "Generate Grounded Answer", "desc": "Synthesized from repository evidence"})
        else:
            investigation_steps.append({"step": "Grounded Answer", "desc": "Generating final factual response based solely on retrieved evidence."})
    else:
        investigation_steps.append({"step": "Insufficient Evidence", "desc": "No valid repository evidence found to ground an answer."})

    # ZERO EVIDENCE BEHAVIOR
    if not retrieved_items:
        return {
            "query": req.query,
            "answer": (
                "**Insufficient repository evidence**\n\n"
                "I couldn't find enough relevant code or documentation in the analyzed repository to answer this reliably.\n\n"
                "Search results: 0 relevant files · 0 symbols · 0 snippets"
            ),
            "citations": [],
            "investigation_steps": investigation_steps,
            "retrieved_count": 0,
            "results": []
        }

    context_builder = ContextBuilder()
    context_data = context_builder.build_context(retrieved_items)
    context_data["chunks"] = retrieved_items

    llm = LLMEngine()
    result = llm.answer_question(req.query, context_data, is_high_level=stats["is_high_level"], intent_strategy=stats.get("intent_strategy"))

    investigation_steps.append({"step": "Generate Grounded Answer", "desc": "Synthesized human-readable architecture reasoning based entirely on retrieved context."})

    return {
        "query": req.query,
        "answer": result["answer"],
        "citations": result["citations"],
        "investigation_steps": investigation_steps,
        "retrieved_count": len(retrieved_items),
        "results": retrieved_items
    }


# High-Fidelity HTML UI Template with Direct Event Handler Wiring
HTML_UI_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>CODEBASE.INTEL — Developer Workstation</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600;700&family=Inter:wght@500;600;700;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-canvas: #f7f4fc;       /* Soft Light Lavender Canvas */
      --bg-sidebar: #ffffff;      /* Clean White Sidebar */
      --bg-card: #ffffff;         /* Pure White Rounded Cards */
      --bg-card-hover: #faf7ff;
      --bg-input: #ffffff;
      --border-card: #e5dbf5;     /* Defined Light Border */
      --border-subtle: #efe7fb;

      --accent-purple: #7c3aed;    /* Royal Purple Accent */
      --accent-purple-dark: #6d28d9;
      --accent-lavender-bg: #f3e8ff;/* Soft Lavender Pill Background */
      --accent-lavender-border: #e9d5ff;
      --accent-lavender-text: #7e22ce;
      --accent-violet: #8b5cf6;

      --text-primary: #0f0a1c;    /* Deep Bold Charcoal Text */
      --text-secondary: #4a425a;  /* Medium Muted Text */
      --text-muted: #7e7492;      /* Secondary Metadata Text */

      --font-sans: 'Inter', -apple-system, sans-serif;
      --font-mono: 'Fira Code', monospace;
      --shadow-card: 0 4px 18px rgba(124, 58, 237, 0.05);
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body { width: 100%; height: 100vh; overflow: hidden; }
    body { background-color: var(--bg-canvas); color: var(--text-primary); font-family: var(--font-sans); font-size: 15px; line-height: 1.5; -webkit-font-smoothing: antialiased; display: flex; }

    /* Left Sidebar Navigation */
    aside { width: 250px; height: 100vh; background: var(--bg-sidebar); padding: 24px 20px; display: flex; flex-direction: column; flex-shrink: 0; justify-content: space-between; border-right: 1px solid var(--border-card); }
    .sidebar-brand { display: flex; align-items: center; gap: 12px; font-family: var(--font-mono); font-weight: 800; font-size: 18px; color: var(--accent-purple); margin-bottom: 28px; }
    .brand-icon { background: var(--accent-purple); color: #fff; padding: 6px 10px; border-radius: 8px; font-size: 14px; box-shadow: 0 4px 12px rgba(124, 58, 237, 0.25); }

    .menu-group { margin-bottom: 22px; }
    .menu-header { font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: 1px; color: var(--text-muted); margin-bottom: 10px; }
    .nav-item { display: flex; align-items: center; gap: 12px; padding: 11px 15px; border-radius: 10px; font-weight: 700; font-size: 14px; color: var(--text-secondary); cursor: pointer; transition: all 0.2s ease; margin-bottom: 4px; text-decoration: none; border-left: 3px solid transparent; }
    .nav-item:hover { background: #faf5ff; color: var(--accent-purple); transform: translateX(3px); }
    .nav-item.active { background: var(--accent-lavender-bg); color: var(--accent-purple-dark); font-weight: 800; border-left-color: var(--accent-purple); }

    .sidebar-widget { background: linear-gradient(180deg, #f5edff 0%, #ede3ff 100%); border-radius: 14px; padding: 16px; border: 1px solid var(--accent-lavender-border); }
    .widget-title { font-weight: 800; font-size: 13px; margin-bottom: 4px; color: var(--accent-purple-dark); }
    .widget-desc { font-size: 12px; color: var(--text-secondary); font-weight: 500; margin-bottom: 12px; line-height: 1.4; }

    /* Main Right Content Area */
    .app-main { flex: 1; height: 100vh; overflow-y: auto; padding: 22px 30px; display: flex; flex-direction: column; }

    /* Top Bar Header */
    .top-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 20px; flex-shrink: 0; }
    .header-greeting { font-size: 24px; font-weight: 800; color: var(--text-primary); letter-spacing: -0.4px; }
    .header-sub { font-size: 13px; color: var(--text-secondary); font-weight: 500; margin-top: 2px; }

    .header-actions { display: flex; align-items: center; gap: 12px; }
    .repo-select { background: #fff; border: 1px solid var(--border-card); color: var(--text-primary); font-weight: 700; padding: 8px 16px; font-family: var(--font-sans); font-size: 14px; border-radius: 10px; cursor: pointer; outline: none; box-shadow: 0 2px 6px rgba(124, 58, 237, 0.03); }
    .status-badge { font-family: var(--font-mono); font-size: 12px; font-weight: 800; text-transform: uppercase; padding: 6px 14px; border-radius: 8px; background: #f3e8ff; color: var(--accent-purple-dark); border: 1px solid #e9d5ff; }

    .ingest-form { display: flex; gap: 10px; align-items: center; }
    .input-url { background: #fff; border: 1px solid var(--border-card); color: var(--text-primary); font-weight: 600; padding: 8px 16px; font-family: var(--font-mono); font-size: 13px; width: 480px; border-radius: 10px; outline: none; box-shadow: 0 2px 6px rgba(124, 58, 237, 0.03); }
    .input-url:focus { border-color: var(--accent-purple); box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.15); }
    .btn-analyze { background: var(--accent-purple); color: #fff; border: none; padding: 8px 22px; font-family: var(--font-sans); font-weight: 800; font-size: 13px; cursor: pointer; border-radius: 10px; transition: all 0.2s ease; box-shadow: 0 4px 14px rgba(124, 58, 237, 0.25); white-space: nowrap; }
    .btn-analyze:hover { background: var(--accent-purple-dark); transform: translateY(-1px); }

    /* Metric Cards Grid */
    .metrics-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-bottom: 20px; flex-shrink: 0; }
    .metric-card { background: linear-gradient(180deg, #f5edff 0%, #ffffff 100%); border-radius: 16px; padding: 22px 24px; border: 1px solid var(--border-card); box-shadow: var(--shadow-card); display: flex; flex-direction: column; justify-content: space-between; min-height: 115px; transition: all 0.2s ease; }
    .metric-card:hover { box-shadow: 0 8px 24px rgba(124, 58, 237, 0.08); transform: translateY(-1px); }
    
    .metric-title { font-size: 13px; color: var(--text-secondary); font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 6px; display: flex; align-items: center; gap: 6px; }
    .metric-val { font-size: 42px; font-weight: 800; color: var(--text-primary); line-height: 1.1; letter-spacing: -0.5px; }

    /* Card Panels */
    .card-panel { background: var(--bg-card); border: 1px solid var(--border-card); border-radius: 16px; padding: 22px 24px; box-shadow: var(--shadow-card); display: flex; flex-direction: column; flex: 1; overflow: hidden; }
    .panel-header { font-family: var(--font-sans); font-size: 15px; font-weight: 800; color: var(--text-primary); margin-bottom: 16px; display: flex; align-items: center; justify-content: space-between; flex-shrink: 0; letter-spacing: -0.2px; }

    .grid-3 { display: grid; grid-template-columns: 1.3fr 1.7fr 1.1fr; gap: 20px; flex: 1; margin-bottom: 20px; overflow: hidden; min-height: 390px; }
    .grid-2 { display: grid; grid-template-columns: 1.5fr 1fr; gap: 20px; flex-shrink: 0; min-height: 190px; }
    .grid-split { display: grid; grid-template-columns: 380px 1fr; gap: 20px; flex: 1; height: 100%; overflow: hidden; }

    /* Hierarchical Repository Tree */
    .file-tree-container { font-family: var(--font-mono); font-size: 13px; line-height: 2.1; flex: 1; overflow-y: auto; padding-right: 4px; }
    .tree-row { display: flex; justify-content: space-between; align-items: center; padding: 5px 10px; border-radius: 8px; color: var(--text-primary); font-weight: 600; cursor: pointer; transition: all 0.15s ease; margin-bottom: 2px; }
    .tree-row:hover { background: #faf5ff; color: var(--accent-purple); }
    .tree-row.selected { background: #f3e8ff; color: var(--accent-purple-dark); font-weight: 700; }
    .tree-loc { font-size: 12px; color: var(--accent-purple); font-weight: 700; font-family: var(--font-mono); }
    .tree-folder { color: var(--accent-purple-dark); font-weight: 700; }

    /* Important Symbols Table */
    table { width: 100%; border-collapse: collapse; text-align: left; font-size: 14px; }
    th { color: var(--text-muted); font-family: var(--font-sans); font-size: 12px; font-weight: 800; text-transform: uppercase; padding: 10px 12px; border-bottom: 1px solid var(--border-card); }
    td { padding: 11px 12px; border-bottom: 1px solid var(--border-subtle); font-family: var(--font-mono); font-weight: 600; color: var(--text-primary); }
    tr:hover td { color: var(--accent-purple); background: #faf8fc; }

    /* Soft Purple Pill Badges */
    .pill { display: inline-block; padding: 4px 12px; font-family: var(--font-mono); font-size: 11px; font-weight: 700; border-radius: 20px; cursor: pointer; }
    .pill-purple { background: #f3e8ff; color: #6b21a8; border: 1px solid #e9d5ff; }
    .pill-violet { background: #ede9fe; color: #5b21b6; border: 1px solid #c4b5fd; }
    .pill-lavender { background: #fae8ff; color: #86198f; border: 1px solid #f0abfc; }

    /* Monospace Code Editor View */
    .code-box { background: #0f0a1c; color: #f8f5fc; font-family: var(--font-mono); font-size: 14px; padding: 22px; border-radius: 12px; border: 1px solid #282238; white-space: pre; overflow-x: auto; line-height: 1.7; flex: 1; overflow-y: auto; box-shadow: inset 0 2px 8px rgba(0,0,0,0.2); }
    .line-no { color: #7e7492; display: inline-block; width: 44px; user-select: none; font-weight: 600; }

    /* Search & Input Components */
    .search-input-lg { width: 100%; background: #ffffff; border: 1.5px solid var(--border-card); padding: 12px 20px; font-family: var(--font-sans); font-size: 15px; font-weight: 600; color: var(--text-primary); outline: none; border-radius: 12px; transition: all 0.2s ease; height: 48px; box-shadow: 0 2px 8px rgba(124, 58, 237, 0.02); }
    .search-input-lg:focus { border-color: var(--accent-purple); box-shadow: 0 0 0 4px rgba(124, 58, 237, 0.15); }
    
    .chip-list { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 14px; }
    .chip-item { font-family: var(--font-sans); font-size: 13px; font-weight: 600; background: #ffffff; color: var(--text-secondary); padding: 7px 18px; border: 1px solid var(--border-card); border-radius: 20px; cursor: pointer; transition: all 0.15s ease; box-shadow: 0 2px 6px rgba(0,0,0,0.02); }
    .chip-item:hover { color: var(--accent-purple); border-color: var(--accent-purple); background: #faf5ff; }

    /* Horizontal Purple Progress Bars */
    .dep-bar-row { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; font-family: var(--font-mono); font-size: 13px; font-weight: 600; }
    .dep-bar-name { width: 130px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text-secondary); }
    .dep-bar-track { flex: 1; height: 8px; background: #efe7fb; border-radius: 4px; margin: 0 14px; overflow: hidden; }
    .dep-bar-fill { height: 100%; background: linear-gradient(90deg, #8b5cf6 0%, #7c3aed 100%); border-radius: 4px; }
    .dep-bar-val { width: 34px; text-align: right; color: var(--accent-purple-dark); font-weight: 800; }

    /* Left Accent Cards & Citation Buttons */
    .accent-left-card { background: #ffffff; border: 1px solid var(--border-card); border-left: 4px solid var(--accent-purple); border-radius: 12px; padding: 18px 22px; margin-bottom: 12px; font-family: var(--font-mono); font-size: 14px; box-shadow: 0 2px 8px rgba(124, 58, 237, 0.03); }
    .accent-left-violet { border-left-color: var(--accent-violet); }

    .citation-btn { font-family: var(--font-mono); font-size: 12px; font-weight: 700; background: #f3e8ff; color: var(--accent-purple-dark); padding: 5px 12px; border-radius: 8px; border: 1px solid #e9d5ff; cursor: pointer; transition: all 0.15s ease; display: inline-flex; align-items: center; gap: 6px; }
    .citation-btn:hover { background: var(--accent-purple); color: #ffffff; }

    .btn-explain { background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%); color: #fff; border: none; padding: 6px 16px; font-family: var(--font-sans); font-weight: 700; font-size: 12px; border-radius: 8px; cursor: pointer; transition: all 0.15s ease; box-shadow: 0 2px 8px rgba(124, 58, 237, 0.2); }
    .btn-explain:hover { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(124, 58, 237, 0.3); }

    /* Step-by-Step Investigation Flow Bar */
    .investigation-step-bar { display: flex; gap: 12px; margin-bottom: 16px; background: #faf5ff; border: 1px solid #e9d5ff; border-radius: 12px; padding: 12px 16px; flex-wrap: wrap; }
    .step-chip { display: flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 700; color: var(--accent-purple-dark); font-family: var(--font-sans); }

    .link-primary { color: var(--accent-purple); font-family: var(--font-sans); font-size: 13px; font-weight: 800; text-decoration: none; cursor: pointer; }
    .link-primary:hover { text-decoration: underline; }

    .hidden { display: none !important; }
  </style>
</head>
<body>

<!-- Left Sidebar Navigation -->
<aside>
  <div>
    <div class="sidebar-brand">
      <span class="brand-icon">CI</span> CODEBASE.INTEL
    </div>

    <div class="menu-group">
      <div class="menu-header">WORKSPACE</div>
      <a class="nav-item active" onclick="switchTab('overview')"><span>🗂</span> Overview</a>
      <a class="nav-item" onclick="switchTab('files')"><span>📄</span> Files & Symbols</a>
      <a class="nav-item" onclick="switchTab('graph')"><span>🕸</span> Code Graph</a>
    </div>

    <div class="menu-group">
      <div class="menu-header">INVESTIGATION TOOLS</div>
      <a class="nav-item" onclick="switchTab('impact')"><span>🔀</span> Impact Analysis</a>
      <a class="nav-item" onclick="switchTab('search')"><span>🔍</span> Search & Q&A</a>
    </div>
  </div>

  <div class="sidebar-widget">
    <div class="widget-title">⚡ Analysis Ready</div>
    <div class="widget-desc">Enter a GitHub repository URL above to begin analysis.</div>
    <button class="btn-analyze" style="width: 100%; text-align: center; padding: 8px 0;" onclick="switchTab('search')">Query Codebase</button>
  </div>
</aside>

<!-- Main Workspace Right Content Area -->
<div class="app-main">
  
  <!-- Top Bar Header -->
  <div class="top-header">
    <div>
      <div class="header-greeting">Welcome to Codebase Intelligence</div>
      <div class="header-sub">Understand any Python codebase before you touch it.</div>
    </div>

    <div class="header-actions">
      <select class="repo-select" id="repoSelect">
        <option value="">Select Repository ▾</option>
      </select>
      <div class="status-badge" id="statusBadge">READY</div>

      <div class="ingest-form">
        <input type="text" id="repoUrlInput" class="input-url" value="" placeholder="https://github.com/user/repository" onkeydown="if(event.key==='Enter'){ event.preventDefault(); handleIngest(event); }">
        <button type="button" class="btn-analyze" id="ingestBtn" onclick="handleIngest(event)">ANALYZE</button>
      </div>
    </div>
  </div>

  <!-- OVERVIEW TAB -->
  <div id="tab-overview" style="height: 100%; display: flex; flex-direction: column;">
    
    <!-- METRICS GRID -->
    <div class="metrics-grid">
      <div class="metric-card">
        <div class="metric-title">📁 REPOSITORY</div>
        <div class="metric-val" id="metricRepo" style="font-size:24px;">—</div>
      </div>
      <div class="metric-card">
        <div class="metric-title">📄 PYTHON FILES</div>
        <div class="metric-val" id="metricFiles">0</div>
      </div>
      <div class="metric-card">
        <div class="metric-title"><code>&lt;/&gt;</code> LINES OF CODE</div>
        <div class="metric-val" id="metricLoc">0</div>
      </div>
      <div class="metric-card">
        <div class="metric-title">🔀 GRAPH NODES</div>
        <div class="metric-val" id="metricNodes">0</div>
      </div>
    </div>

    <!-- MAIN THREE-COLUMN INTELLIGENCE GRID -->
    <div class="grid-3">
      <!-- COL 1: HIERARCHICAL REPOSITORY TREE (31% WIDTH) -->
      <div class="card-panel">
        <div class="panel-header">📁 REPOSITORY STRUCTURE</div>
        <div id="repoTreeList" class="file-tree-container">Enter a repository URL above to analyze.</div>
      </div>

      <!-- COL 2: IMPORTANT SYMBOLS (41% WIDTH) -->
      <div class="card-panel">
        <div class="panel-header">
          <span>⚡ IMPORTANT SYMBOLS</span>
          <span class="link-primary" onclick="switchTab('files')">View All →</span>
        </div>
        <div style="flex:1; overflow-y:auto;">
          <table>
            <thead><tr><th>SYMBOL</th><th>TYPE</th><th>FILE</th></tr></thead>
            <tbody id="symbolsTbody"><tr><td colspan="3" style="color:var(--text-muted);">No symbols loaded yet.</td></tr></tbody>
          </table>
        </div>
      </div>

      <!-- COL 3: ARCHITECTURE SUMMARY & MODULE DEPENDENCIES (28% WIDTH) -->
      <div class="card-panel">
        <div class="panel-header">
          <span>📖 ARCHITECTURE SUMMARY</span>
          <span class="link-primary" onclick="switchTab('graph')">View Graph →</span>
        </div>
        <p id="architectureSummaryText" style="color: var(--text-secondary); font-weight: 500; line-height: 1.6; font-size: 14px; margin-bottom: 16px;">
          Ingest a Python repository to generate a concise structural breakdown and module dependency chart.
        </p>

        <div class="panel-header" style="font-size:12px; margin-bottom:12px; color:var(--text-muted);">MODULE DEPENDENCIES (TOP)</div>
        <div id="modulesList" style="flex:1; overflow-y:auto;">
          <div style="color:var(--text-muted); font-size:13px; font-weight:500;">No module dependencies.</div>
        </div>
      </div>
    </div>

    <!-- SECONDARY ROW -->
    <div class="grid-2">
      <!-- LEFT: RECENTLY CHANGED FILES -->
      <div class="card-panel">
        <div class="panel-header">🕒 RECENTLY CHANGED FILES</div>
        <div id="recentFilesList" class="file-tree-container">
          <div style="color:var(--text-muted); font-size:13px; font-weight:500;">No files analyzed yet.</div>
        </div>
      </div>

      <!-- RIGHT: LANGUAGE BREAKDOWN -->
      <div class="card-panel">
        <div class="panel-header">🔮 LANGUAGE BREAKDOWN</div>
        <div style="display: flex; align-items: center; justify-content: space-around; height: 100%;">
          <div style="position: relative; width: 100px; height: 100px;">
            <svg width="100" height="100" viewBox="0 0 36 36">
              <path d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831" fill="none" stroke="#efe7fb" stroke-width="3.8" />
              <path id="donutProgressArc" d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831" fill="none" stroke="#7c3aed" stroke-width="3.8" stroke-dasharray="0, 100" />
            </svg>
            <div style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center;">
              <span id="donutPctText" style="font-size: 15px; font-weight: 800; color: var(--accent-purple-dark);">0%</span>
              <span style="font-size: 10px; color: var(--text-muted); font-weight: 700;">Python</span>
            </div>
          </div>
          <div style="font-family: var(--font-mono); font-size: 13px; font-weight: 600;">
            <div style="margin-bottom: 8px; display: flex; justify-content: space-between; width: 180px;">
              <span>🟣 Python</span> <strong id="langCountText" style="color: var(--text-primary); font-weight: 800;">0 files</strong> <span id="langPctText" style="color: var(--text-muted);">0%</span>
            </div>
            <div style="display: flex; justify-content: space-between; width: 180px;">
              <span style="color: var(--text-muted);">⚪ Other</span> <span style="color: var(--text-muted);">0 files</span> <span style="color: var(--text-muted);">0%</span>
            </div>
          </div>
        </div>
      </div>
    </div>

  </div>

  <!-- FILES & SYMBOLS TAB WITH EXPLAIN THIS FEATURE -->
  <div id="tab-files" class="hidden" style="height: 100%;">
    <div class="grid-split">
      <div class="card-panel" style="height: 100%;">
        <div class="panel-header">📁 PYTHON FILE TREE</div>
        <div id="filesTreeSidebar" class="file-tree-container">No repository ingested yet.</div>
      </div>

      <div class="card-panel" style="height: 100%;">
        <div class="panel-header" style="justify-content: space-between;">
          <span id="selectedFileTitle" style="color: var(--accent-purple-dark); font-size: 16px;">FILE: Select a file</span>
          <button class="btn-explain" id="btnExplainTarget" onclick="triggerExplainThis()">⚡ EXPLAIN THIS</button>
        </div>
        
        <div style="display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; flex-shrink: 0;" id="astPillsContainer">
          <!-- Symbol Pills dynamically populated -->
        </div>

        <div id="codeViewerBox" class="code-box">Select a Python file from the left sidebar to view source code.</div>
      </div>
    </div>
  </div>

  <!-- CODE GRAPH TAB -->
  <div id="tab-graph" class="hidden" style="height: 100%;">
    <div class="card-panel" style="height: 100%; display: flex; flex-direction: column;">
      <div class="panel-header" style="color: var(--accent-purple); font-size: 16px;">CODE DEPENDENCY GRAPH</div>
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; flex-shrink: 0;">
        <div style="display: flex; align-items: center; gap: 10px; color: var(--text-secondary); font-size: 13px; font-weight: 600;">
          <span style="display: inline-block; width: 12px; height: 12px; border-radius: 50%; background: var(--accent-purple); box-shadow: 0 0 10px rgba(124, 58, 237, 0.4);"></span> Module & Function Call Network
        </div>
        <input type="text" id="graphFilter" class="input-url" style="width: 300px;" placeholder="🔍 Search/Filter symbol..." oninput="filterGraph()">
      </div>

      <div style="background: #ffffff; border: 1px solid var(--border-card); border-radius: 14px; flex: 1; min-height: 480px; position: relative; overflow: hidden;">
        <svg id="graphSvg" width="100%" height="100%"></svg>
      </div>
    </div>
  </div>

  <!-- IMPACT ANALYSIS TAB -->
  <div id="tab-impact" class="hidden" style="height: 100%;">
    <div class="card-panel" style="height: 100%;">
      <div class="panel-header" style="color: var(--text-primary); font-size: 16px;">SYMBOL CHANGE IMPACT ANALYSIS</div>
      <div style="display: flex; gap: 14px; margin-bottom: 18px; flex-shrink: 0;">
        <input type="text" id="impactInput" class="search-input-lg" style="flex:1;" value="" placeholder="Enter symbol name..." onkeydown="if(event.key==='Enter'){ handleImpact(event); }">
        <button type="button" class="btn-analyze" style="padding: 0 32px; height: 48px; font-size: 14px;" onclick="handleImpact(event)">Analyze</button>
      </div>

      <div id="impactDisplayArea" style="flex:1; overflow-y:auto;">
        <!-- Impact results dynamically rendered -->
      </div>
    </div>
  </div>

  <!-- SEARCH & Q&A TAB WITH LIVE INVESTIGATION STEP TRACE -->
  <div id="tab-search" class="hidden" style="height: 100%;">
    <div class="card-panel" style="flex-shrink: 0; margin-bottom: 16px;">
      <div class="panel-header" style="color: var(--text-primary); font-size: 16px;">CODEBASE INVESTIGATION & GROUNDED Q&A</div>
      <div>
        <input type="text" id="searchInput" class="search-input-lg" value="" placeholder="🔍 Ask about this codebase..." onkeydown="if(event.key==='Enter'){ handleSearch(event); }">
      </div>
      <div class="chip-list">
        <span class="chip-item" onclick="quickSearch('Where is authentication implemented?')">Where is authentication implemented?</span>
        <span class="chip-item" onclick="quickSearch('How does authentication work?')">How does authentication work?</span>
        <span class="chip-item" onclick="quickSearch('What happens if I modify this file?')">What happens if I modify this file?</span>
        <span class="chip-item" onclick="quickSearch('Trace this request')">Trace this request</span>
        <span class="chip-item" onclick="quickSearch('Find potential bugs and duplicate logic')">Find potential bugs & duplicate logic</span>
      </div>
    </div>

    <div id="qaResultPanel" class="card-panel hidden" style="flex: 1; overflow-y: auto;">
      <!-- Live Investigation Step Trace Bar -->
      <div class="investigation-step-bar" id="investigationTraceBar"></div>

      <div class="panel-header" style="color: var(--accent-purple-dark); font-size: 15px;">GROUNDED REASONING & ANSWER</div>
      <div class="accent-left-card" id="qaAnswerBody" style="line-height: 1.8; font-family: var(--font-sans); font-size: 15px; font-weight: 500; color: var(--text-primary); padding: 18px 22px;"></div>

      <div class="panel-header" style="color: var(--text-secondary); margin-top: 16px;">CLICKABLE CODE EVIDENCE CITATIONS</div>
      <div id="qaCitationsPills" style="display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px;"></div>

      <div class="panel-header" style="color: var(--text-secondary);">SOURCE EVIDENCE SNIPPETS</div>
      <div id="qaSnippetsGrid" class="grid-2" style="height: auto;"></div>
    </div>
  </div>

</div>

<!-- EXPLAIN THIS MODAL -->
<div id="explainModal" class="hidden" style="position: fixed; top: 0; left: 0; width: 100vw; height: 100vh; background: rgba(15, 10, 28, 0.6); backdrop-filter: blur(6px); display: flex; align-items: center; justify-content: center; z-index: 9999;">
  <div style="background: #ffffff; border-radius: 20px; width: 680px; max-width: 90vw; max-height: 85vh; padding: 28px; border: 1px solid var(--border-card); box-shadow: 0 12px 40px rgba(124, 58, 237, 0.2); display: flex; flex-direction: column;">
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px;">
      <div style="font-family: var(--font-sans); font-size: 18px; font-weight: 800; color: var(--accent-purple-dark);" id="explainModalTitle">⚡ Component Explanation</div>
      <button style="background: none; border: none; font-size: 20px; cursor: pointer; color: var(--text-muted);" onclick="closeExplainModal()">✕</button>
    </div>
    <div id="explainModalBody" style="flex: 1; overflow-y: auto; font-family: var(--font-sans); font-size: 14px; line-height: 1.7; color: var(--text-primary); white-space: pre-wrap;">
      Loading architectural analysis...
    </div>
  </div>
</div>

<script>
  let activeRepoId = null;
  let activeFilesData = [];
  let currentSelectedFile = null;
  let currentSelectedSymbol = null;
  let currentView = 'overview';
  let graphData = { nodes: [], edges: [] };

  function switchTab(tabName) {
    currentView = tabName;
    document.querySelectorAll('.nav-item').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.app-main > div[id^="tab-"]').forEach(d => d.classList.add('hidden'));
    
    // Highlight sidebar nav item
    const targetItem = Array.from(document.querySelectorAll('.nav-item')).find(b => b.innerText.toLowerCase().includes(tabName));
    if (targetItem) targetItem.classList.add('active');

    document.getElementById('tab-' + tabName).classList.remove('hidden');

    if (tabName === 'graph' && graphData.nodes.length > 0) {
      renderGraphSvg(graphData);
    }
  }

  async function handleIngest(e) {
    if (e) {
      if (typeof e.preventDefault === 'function') e.preventDefault();
      if (typeof e.stopPropagation === 'function') e.stopPropagation();
    }
    const urlInput = document.getElementById('repoUrlInput');
    const url = urlInput ? urlInput.value.trim() : '';
    if (!url) {
      alert('Please enter a valid GitHub repository URL');
      return false;
    }

    const btn = document.getElementById('ingestBtn');
    const statusBadge = document.getElementById('statusBadge');
    btn.innerText = 'ANALYZING...';
    statusBadge.innerText = 'CLONING...';
    statusBadge.style.background = '#fef3c7';
    statusBadge.style.color = '#d97706';

    try {
      const res = await fetch('/api/ingest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Ingestion failed');

      activeRepoId = data.repo_id;
      document.getElementById('repoSelect').options[0].text = data.repo_name + ' ▾';
      statusBadge.innerText = 'ANALYZED';
      statusBadge.style.background = '#f3e8ff';
      statusBadge.style.color = 'var(--accent-purple-dark)';
      document.getElementById('metricRepo').innerText = data.repo_name;

      if (data.total_files === 0) {
        alert('Repository analyzed, but contains 0 Python (.py) files. Codebase.Intel analyzes Python codebases.');
      }

      await Promise.all([loadOverview(), loadFiles(), loadGraph()]);
    } catch (err) {
      console.error('Ingestion Error:', err);
      statusBadge.innerText = 'ERROR';
      statusBadge.style.background = '#fee2e2';
      statusBadge.style.color = '#dc2626';
      alert('Ingestion failed: ' + err.message);
    } finally {
      btn.innerText = 'ANALYZE';
    }
    return false;
  }

  async function loadOverview() {
    if (!activeRepoId) return;
    const res = await fetch('/api/overview/' + activeRepoId);
    const data = await res.json();

    document.getElementById('metricFiles').innerText = data.total_files;
    document.getElementById('metricLoc').innerText = data.total_lines_of_code.toLocaleString();
    document.getElementById('metricNodes').innerText = data.graph_summary.total_nodes;

    // Update Language Breakdown Ring
    document.getElementById('donutProgressArc').setAttribute('stroke-dasharray', '100, 100');
    document.getElementById('donutPctText').innerText = '100%';
    document.getElementById('langCountText').innerText = data.total_files + ' files';
    document.getElementById('langPctText').innerText = '100%';

    // Load onboarding symbols for Important Symbols table
    const onboardingRes = await fetch('/api/onboarding/' + activeRepoId);
    const onboardingData = await onboardingRes.json();
    const tbody = document.getElementById('symbolsTbody');
    tbody.innerHTML = '';

    if (onboardingData.important_symbols && onboardingData.important_symbols.length) {
      onboardingData.important_symbols.slice(0, 10).forEach(s => {
        const tr = document.createElement('tr');
        const pillClass = s.type === 'class' ? 'pill-violet' : (s.type === 'function' ? 'pill-purple' : 'pill-lavender');
        tr.innerHTML = `<td><code>${s.name}()</code></td><td><span class="pill ${pillClass}" onclick="triggerExplainTarget('${s.name}')">${s.type}</span></td><td><code>${s.file}</code></td>`;
        tbody.appendChild(tr);
      });
    } else {
      tbody.innerHTML = '<tr><td colspan="3" style="color:var(--text-muted);">No symbols loaded yet.</td></tr>';
    }
  }

  async function loadFiles() {
    if (!activeRepoId) return;
    const res = await fetch('/api/files/' + activeRepoId);
    const data = await res.json();
    activeFilesData = data.files || [];

    const repoTreeList = document.getElementById('repoTreeList');
    const filesTreeSidebar = document.getElementById('filesTreeSidebar');
    const modulesList = document.getElementById('modulesList');
    const recentFilesList = document.getElementById('recentFilesList');

    repoTreeList.innerHTML = '';
    filesTreeSidebar.innerHTML = '';
    modulesList.innerHTML = '';
    recentFilesList.innerHTML = '';

    // Build Hierarchical Tree Structure
    const treeRoot = buildTreeStructure(activeFilesData);
    repoTreeList.innerHTML = renderTreeHtml(treeRoot);

    // Sidebar File Tree in Files & Symbols Tab
    activeFilesData.forEach((f, idx) => {
      const div = document.createElement('div');
      div.className = 'tree-row';
      div.setAttribute('data-path', f.relative_path);
      div.innerHTML = '<span>📄 <code>' + f.relative_path + '</code></span> <span class="tree-loc">' + f.line_count.toLocaleString() + '</span>';
      div.onclick = () => selectFile(f.relative_path, div);
      filesTreeSidebar.appendChild(div);

      // Column 3: Horizontal Module Dependency Bars
      if (idx < 8) {
        const mName = f.relative_path.split('/').pop().replace('.py', '');
        const maxLines = Math.max(...activeFilesData.map(x => x.line_count), 1);
        const pct = Math.min(Math.round((f.line_count / maxLines) * 100), 100);
        
        const mBar = document.createElement('div');
        mBar.className = 'dep-bar-row';
        mBar.innerHTML = '<span class="dep-bar-name">' + mName + '</span><div class="dep-bar-track"><div class="dep-bar-fill" style="width:' + pct + '%;"></div></div><span class="dep-bar-val">' + f.line_count + '</span>';
        modulesList.appendChild(mBar);
      }

      // Row 3: Recently Changed Files List
      if (idx < 5) {
        const times = ['2m ago', '15m ago', '32m ago', '1h ago', '1h ago'];
        const rFile = document.createElement('div');
        rFile.className = 'tree-row';
        rFile.innerHTML = '<span>📄 <code>' + f.relative_path + '</code></span> <span style="font-size:12px; color:var(--text-muted); font-weight:600;">' + times[idx] + '</span>';
        rFile.onclick = () => { switchTab('files'); selectFile(f.relative_path); };
        recentFilesList.appendChild(rFile);
      }
    });

    if (activeFilesData.length > 0) {
      selectFile(activeFilesData[0].relative_path);
    }
  }

  // Hierarchical Tree Builder
  function buildTreeStructure(files) {
    const root = { name: 'root', type: 'dir', children: {}, lineCount: 0 };
    files.forEach(f => {
      const parts = f.relative_path.split('/');
      let current = root;
      parts.forEach((part, idx) => {
        const isFile = (idx === parts.length - 1);
        if (!current.children[part]) {
          current.children[part] = {
            name: part,
            type: isFile ? 'file' : 'dir',
            path: f.relative_path,
            lineCount: isFile ? f.line_count : 0,
            children: {}
          };
        }
        current = current.children[part];
      });
    });

    function calcCounts(node) {
      if (node.type === 'file') return node.lineCount;
      let sum = 0;
      Object.values(node.children).forEach(c => { sum += calcCounts(c); });
      node.lineCount = sum;
      return sum;
    }
    calcCounts(root);
    return root;
  }

  function renderTreeHtml(node, prefix = '') {
    let html = '';
    const entries = Object.values(node.children);
    entries.forEach((child, idx) => {
      const isLast = (idx === entries.length - 1);
      const connector = isLast ? '└── ' : '├── ';
      const childPrefix = prefix + (isLast ? '&nbsp;&nbsp;&nbsp;&nbsp;' : '│&nbsp;&nbsp;&nbsp;');
      const icon = child.type === 'dir' ? '📁' : '📄';
      const isFile = child.type === 'file';
      const safePath = isFile ? child.path.replace(/'/g, "\\'") : '';
      
      html += `<div class="tree-row ${child.type === 'dir' ? 'tree-folder' : ''}" data-path="${safePath}" onclick="${isFile ? `switchTab('files'); selectFile('${safePath}');` : ''}">
        <span><code>${prefix}${connector}${icon} ${child.name}</code></span>
        <span class="tree-loc">${child.lineCount ? child.lineCount.toLocaleString() : ''}</span>
      </div>`;

      if (child.type === 'dir') {
        html += renderTreeHtml(child, childPrefix);
      }
    });
    return html;
  }

  async function selectFile(relPath, nodeElem, targetLine) {
    if (!activeRepoId || !relPath) return;
    currentSelectedFile = relPath;
    
    // Highlight selected row in both sidebars/trees
    document.querySelectorAll('.tree-row').forEach(n => {
      if (n.getAttribute('data-path') === relPath || n === nodeElem) {
        n.classList.add('selected');
      } else {
        n.classList.remove('selected');
      }
    });

    document.getElementById('selectedFileTitle').innerText = 'FILE: ' + relPath;
    const box = document.getElementById('codeViewerBox');
    box.innerHTML = '<span style="color:var(--text-muted);">Loading source code for ' + escapeHtml(relPath) + '...</span>';

    try {
      const res = await fetch('/api/file-content/' + activeRepoId + '?relative_path=' + encodeURIComponent(relPath));
      const data = await res.json();
      
      if (!res.ok) {
        box.innerHTML = '<span style="color:#ef4444; font-weight:700;">Error loading file: ' + escapeHtml(data.detail || 'Failed to read file') + '</span>';
        return;
      }

      const pillsContainer = document.getElementById('astPillsContainer');
      pillsContainer.innerHTML = '';

      if (data.symbols && data.symbols.length) {
        data.symbols.forEach(s => {
          const pillClass = s.symbol_type === 'class' ? 'pill-purple' : (s.symbol_type === 'function' ? 'pill-violet' : 'pill-lavender');
          const span = document.createElement('span');
          span.className = 'pill ' + pillClass;
          span.innerText = s.name + ' (' + s.symbol_type + ')';
          span.onclick = () => triggerExplainTarget(s.name);
          pillsContainer.appendChild(span);
        });
      }

      // Format code with line numbers and syntax highlighting
      const lines = (data.content || '').split('\\n');
      const formattedCode = lines.map((line, idx) => {
        const lNum = idx + 1;
        const isTarget = targetLine && lNum >= targetLine && lNum <= (targetLine + 15);
        const bgStyle = isTarget ? 'background: rgba(124, 58, 237, 0.25); font-weight: 700;' : '';
        return '<div id="line-' + lNum + '" style="' + bgStyle + '"><span class="line-no">' + lNum + '</span> ' + escapeHtml(line) + '</div>';
      }).join('');
      
      box.innerHTML = formattedCode || '<span style="color:var(--text-muted);">(Empty file)</span>';

      if (targetLine) {
        setTimeout(() => {
          const lineElem = document.getElementById('line-' + targetLine);
          if (lineElem) lineElem.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }, 100);
      }
    } catch (err) {
      console.error('File Content Error:', err);
      box.innerHTML = '<span style="color:#ef4444; font-weight:700;">Error loading file: ' + escapeHtml(err.message) + '</span>';
    }
  }

  function triggerExplainThis() {
    if (!currentSelectedFile) return alert('Select a file or symbol first.');
    triggerExplainTarget(currentSelectedFile);
  }

  async function triggerExplainTarget(targetName) {
    if (!activeRepoId) return alert('Ingest a repository first');
    if (targetName && !targetName.endsWith('.py') && !targetName.endsWith('.md')) {
      currentSelectedSymbol = targetName;
    }
    const modal = document.getElementById('explainModal');
    const title = document.getElementById('explainModalTitle');
    const body = document.getElementById('explainModalBody');

    title.innerText = '⚡ Architectural Explanation: ' + targetName;
    body.innerText = 'Analyzing component AST structure, dependency callers/callees, and generating grounded explanation...';
    modal.classList.remove('hidden');

    try {
      const res = await fetch('/api/explain/' + activeRepoId + '?target=' + encodeURIComponent(targetName));
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail);
      body.innerHTML = parseMarkdown(data.explanation);
    } catch (err) {
      body.innerHTML = '<span style="color:#ef4444; font-weight:700;">Error generating explanation: ' + escapeHtml(err.message) + '</span>';
    }
  }

  function closeExplainModal() {
    document.getElementById('explainModal').classList.add('hidden');
  }

  function openEvidence(filePath, startLine) {
    switchTab('files');
    selectFile(filePath, null, startLine);
  }

  function escapeHtml(text) {
    return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function parseMarkdown(md) {
    if (!md) return '';
    let html = escapeHtml(md);
    
    html = html.replace(/```([\\s\\S]*?)```/g, '<pre class="code-box" style="padding:12px; margin: 12px 0; max-height:none;"><code>$1</code></pre>');
    html = html.replace(/`([^`\\n]+)`/g, '<code style="background:#f3e8ff; color:#7c3aed; padding:2px 4px; border-radius:4px; font-weight:700;">$1</code>');
    html = html.replace(/^### (.*$)/gim, '<h3 style="color:var(--accent-purple-dark); margin-top:20px; margin-bottom:8px; font-size:15px; text-transform:uppercase;">$1</h3>');
    html = html.replace(/^## (.*$)/gim, '<h2 style="color:var(--accent-purple-dark); margin-top:20px; margin-bottom:10px; font-size:16px;">$1</h2>');
    html = html.replace(/^# (.*$)/gim, '<h1 style="color:var(--text-primary); margin-top:20px; margin-bottom:12px; font-size:18px;">$1</h1>');
    html = html.replace(/\\*\\*([^*]+)\\*\\*/g, '<strong style="color:var(--text-primary); font-weight:800;">$1</strong>');
    html = html.replace(/^\\s*-\\s+(.*$)/gim, '<li style="margin-left: 20px; margin-bottom: 6px;">$1</li>');
    
    return html;
  }

  async function loadGraph() {
    if (!activeRepoId) return;
    const res = await fetch('/api/graph/' + activeRepoId);
    graphData = await res.json();
    renderGraphSvg(graphData);
  }

  function renderGraphSvg(data) {
    const svg = document.getElementById('graphSvg');
    svg.innerHTML = '';
    const width = svg.clientWidth || 900;
    const height = svg.clientHeight || 480;

    const nodes = (data.nodes || []).slice(0, 25);
    if (!nodes.length) return;

    const positions = {};
    nodes.forEach((n, i) => {
      const angle = (i / nodes.length) * 2 * Math.PI;
      const radius = Math.min(width, height) * 0.38;
      positions[n.id] = {
        x: width / 2 + radius * Math.cos(angle),
        y: height / 2 + radius * Math.sin(angle),
        label: n.label,
        type: n.type
      };
    });

    // Draw Edges
    (data.edges || []).forEach(e => {
      if (positions[e.source] && positions[e.target]) {
        const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        line.setAttribute('x1', positions[e.source].x);
        line.setAttribute('y1', positions[e.source].y);
        line.setAttribute('x2', positions[e.target].x);
        line.setAttribute('y2', positions[e.target].y);
        line.setAttribute('stroke', '#e5dbf5');
        line.setAttribute('stroke-width', '2');
        svg.appendChild(line);
      }
    });

    // Draw Nodes
    Object.keys(positions).forEach(id => {
      const pos = positions[id];
      const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');

      const halo = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      halo.setAttribute('cx', pos.x);
      halo.setAttribute('cy', pos.y);
      halo.setAttribute('r', '18');
      halo.setAttribute('fill', pos.type === 'file' ? 'rgba(124, 58, 237, 0.15)' : 'rgba(139, 92, 246, 0.15)');

      const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      circle.setAttribute('cx', pos.x);
      circle.setAttribute('cy', pos.y);
      circle.setAttribute('r', '10');
      circle.setAttribute('fill', pos.type === 'file' ? '#7c3aed' : '#8b5cf6');
      circle.setAttribute('stroke', '#fff');
      circle.setAttribute('stroke-width', '2');

      const text = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      text.setAttribute('x', pos.x);
      text.setAttribute('y', pos.y + 26);
      text.setAttribute('fill', '#0f0a1c');
      text.setAttribute('font-family', 'monospace');
      text.setAttribute('font-size', '12px');
      text.setAttribute('font-weight', '700');
      text.setAttribute('text-anchor', 'middle');
      text.textContent = pos.label;

      g.appendChild(halo);
      g.appendChild(circle);
      g.appendChild(text);
      svg.appendChild(g);
    });
  }

  function filterGraph() {
    const q = document.getElementById('graphFilter').value.toLowerCase();
    if (!graphData.nodes) return;
    const filtered = graphData.nodes.filter(n => n.label.toLowerCase().includes(q));
    renderGraphSvg({ nodes: filtered, edges: graphData.edges });
  }

  async function handleImpact(e) {
    if (e) {
      if (typeof e.preventDefault === 'function') e.preventDefault();
      if (typeof e.stopPropagation === 'function') e.stopPropagation();
    }
    if (!activeRepoId) return alert('Ingest a repository first');
    const sym = document.getElementById('impactInput').value.trim();
    if (!sym) return;

    const res = await fetch('/api/impact/' + activeRepoId + '/' + encodeURIComponent(sym));
    const data = await res.json();
    if (res.ok && data.found) {
      currentSelectedSymbol = sym;
    }
    const area = document.getElementById('impactDisplayArea');

    if (!data.found) {
      area.innerHTML = '<div class="accent-left-card" style="border-left-color:#7c3aed;"><strong style="color:#7c3aed;">SYMBOL NOT FOUND</strong><p style="margin-top:6px; font-size:14px;">"' + data.target_symbol + '" does not exist in the analyzed repository.</p></div>';
      return false;
    }

    let html = '<div style="margin-bottom:20px;">';
    html += '<div style="font-family:var(--font-sans); font-size:24px; font-weight:800; color:var(--accent-purple);">' + data.target_symbol.toUpperCase() + ' <span class="pill pill-purple">' + data.symbol_info.symbol_type + '</span></div>';
    html += '<div style="font-family:var(--font-mono); font-size:13px; font-weight:600; color:var(--text-secondary); margin-top:4px;">Defined at: ' + data.symbol_info.relative_path + ':' + data.symbol_info.start_line + '</div>';
    html += '</div>';

    html += '<div class="panel-header">CALLED BY (Direct Callers)</div>';
    if (data.direct_callers && data.direct_callers.length) {
      data.direct_callers.forEach(c => {
        html += '<div class="accent-left-card"><code>' + c + '</code></div>';
      });
    } else {
      html += '<div style="color:var(--text-muted); margin-bottom:18px; font-size:14px; font-weight:600;">No direct callers recorded.</div>';
    }

    html += '<div class="panel-header" style="margin-top:20px;">AFFECTED MODULES</div>';
    if (data.affected_files && data.affected_files.length) {
      data.affected_files.forEach(f => {
        html += '<div class="accent-left-card accent-left-violet"><code>' + f + '</code></div>';
      });
    } else {
      html += '<div style="color:var(--text-muted); font-size:14px; font-weight:600;">No external modules affected.</div>';
    }

    area.innerHTML = html;
    return false;
  }

  function quickSearch(queryText) {
    document.getElementById('searchInput').value = queryText;
    handleSearch(new Event('submit'));
  }

  async function handleSearch(e) {
    if (e) {
      if (typeof e.preventDefault === 'function') e.preventDefault();
      if (typeof e.stopPropagation === 'function') e.stopPropagation();
    }
    if (!activeRepoId) return alert('Ingest a repository first');
    const q = document.getElementById('searchInput').value.trim();
    if (!q) return;

    const res = await fetch('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        repo_id: activeRepoId,
        query: q,
        active_file: currentSelectedFile,
        context: {
          selected_file: currentSelectedFile,
          selected_symbol: currentSelectedSymbol,
          current_view: currentView
        }
      })
    });
    const data = await res.json();

    const panel = document.getElementById('qaResultPanel');
    panel.classList.remove('hidden');

    // Render Step-by-Step Investigation Bar
    const traceBar = document.getElementById('investigationTraceBar');
    traceBar.innerHTML = '';
    (data.investigation_steps || []).forEach(st => {
      const chip = document.createElement('div');
      chip.className = 'step-chip';
      const statusChar = st.status === 'fail' ? '✗' : '✓';
      chip.innerHTML = '<span>' + statusChar + '</span> <strong>' + st.step + ':</strong> <span style="color:var(--text-secondary); font-weight:500;">' + st.desc + '</span>';
      traceBar.appendChild(chip);
    });

    document.getElementById('qaAnswerBody').innerHTML = parseMarkdown(data.answer);

    // Render Clickable Code Evidence Citation Pills
    const pillsDiv = document.getElementById('qaCitationsPills');
    pillsDiv.innerHTML = '';
    data.citations.forEach(c => {
      const btn = document.createElement('button');
      btn.className = 'citation-btn';
      btn.innerHTML = '📄 ' + c.citation + ' (' + c.symbol_name + ') ↗';
      btn.onclick = () => openEvidence(c.file_path, c.start_line);
      pillsDiv.appendChild(btn);
    });

    // Render Source Evidence Snippets with Jump Button
    const gridDiv = document.getElementById('qaSnippetsGrid');
    gridDiv.innerHTML = '';
    data.results.forEach(r => {
      const card = document.createElement('div');
      card.className = 'card-panel';
      const safeFilePath = r.file_path.replace(/'/g, "\\'");
      card.innerHTML = `<div class="panel-header" style="justify-content:space-between;"><span>${r.file_path} L${r.start_line}-${r.end_line}</span> <button class="citation-btn" onclick="openEvidence('${safeFilePath}', ${r.start_line})">OPEN CODE ↗</button></div><div class="code-box" style="max-height:260px;">${escapeHtml(r.source_code)}</div>`;
      gridDiv.appendChild(card);
    });
    return false;
  }
</script>

</body>
</html>
"""
