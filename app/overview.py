from typing import Any, Dict, List
from app.graph import CodeGraph
from app.indexer import StructuralIndex


class OverviewGenerator:
    """Generates structural repository overviews and interactive developer onboarding guides."""

    def __init__(self, indexer: StructuralIndex, graph: CodeGraph):
        self.indexer = indexer
        self.graph = graph

    def generate_overview(self, repo_id: str, repo_name: str) -> Dict[str, Any]:
        """Generates architectural summary, key entry points, and statistics for the repository."""
        files = self.indexer.get_repository_files(repo_id)
        total_files = len(files)
        total_lines = sum(f["line_count"] for f in files)

        # Identify potential entry points
        entry_point_names = {"main.py", "app.py", "cli.py", "index.py", "server.py", "ingestion.py"}
        entry_points = [f["relative_path"] for f in files if Path(f["relative_path"]).name.lower() in entry_point_names]

        # Aggregate major modules
        modules = [f["relative_path"] for f in files if not f["relative_path"].startswith("test")]

        return {
            "repository_name": repo_name,
            "total_files": total_files,
            "total_lines_of_code": total_lines,
            "languages": {"Python": total_files},
            "entry_points": entry_points,
            "major_modules": modules[:10],
            "graph_summary": {
                "total_nodes": len(self.graph.nodes),
                "total_edges": sum(len(edges) for edges in self.graph.adjacency.values())
            }
        }

    def generate_onboarding_guide(self, repo_id: str, repo_name: str) -> Dict[str, Any]:
        """Generates a step-by-step developer onboarding walkthrough for understanding the codebase."""
        overview = self.generate_overview(repo_id, repo_name)
        files = self.indexer.get_repository_files(repo_id)

        # Classify key symbols
        important_symbols = []
        for f in files[:5]:
            symbols = self.indexer.get_file_symbols(repo_id, f["relative_path"])
            for sym in symbols:
                if sym["symbol_type"] in ("class", "function"):
                    important_symbols.append({
                        "name": sym["name"],
                        "type": sym["symbol_type"],
                        "file": f["relative_path"],
                        "line": sym["start_line"]
                    })

        return {
            "repository_name": repo_name,
            "summary": f"Repository '{repo_name}' contains {overview['total_files']} files and {overview['total_lines_of_code']} lines of code.",
            "recommended_starting_files": overview["entry_points"] or [f["relative_path"] for f in files[:3]],
            "important_symbols": important_symbols[:8],
            "architecture_flow": "Entry Points -> Core Modules -> Utilities / Database",
            "onboarding_steps": [
                "1. Inspect key entry point files to understand application initialization.",
                "2. Review major modules and structural symbol definitions.",
                "3. Use the Search and Graph Explorer to trace caller-callee workflows."
            ]
        }


# Import Path locally to avoid top-level issues
from pathlib import Path
