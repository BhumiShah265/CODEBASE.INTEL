from typing import Any, Dict, List, Set, Optional
from app.indexer import StructuralIndex


class CodeGraph:
    """Directed Code Graph for representing structural code dependencies, call trees, and impact paths."""

    def __init__(self):
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.adjacency: Dict[str, List[Dict[str, str]]] = {}
        self.reverse_adjacency: Dict[str, List[Dict[str, str]]] = {}

    def add_node(self, node_id: str, label: str, node_type: str, metadata: Optional[Dict[str, Any]] = None):
        """Adds a entity node (file, function, class, module) to the graph."""
        if node_id not in self.nodes:
            self.nodes[node_id] = {
                "id": node_id,
                "label": label,
                "type": node_type,
                "metadata": metadata or {}
            }
            self.adjacency[node_id] = []
            self.reverse_adjacency[node_id] = []

    def add_edge(self, source_id: str, target_id: str, relationship: str):
        """Adds a directed relationship edge between two nodes (e.g. CALLS, IMPORTS, INHERITS)."""
        if source_id in self.nodes and target_id in self.nodes:
            # Prevent duplicate edges
            if not any(e["target"] == target_id and e["relationship"] == relationship for e in self.adjacency[source_id]):
                self.adjacency[source_id].append({"target": target_id, "relationship": relationship})
                self.reverse_adjacency[target_id].append({"source": source_id, "relationship": relationship})

    def build_from_index(self, indexer: StructuralIndex, repo_id: str):
        """Populates the graph from SQLite structural index tables."""
        files = indexer.get_repository_files(repo_id)

        # 1. Add file nodes
        for f in files:
            file_node_id = f"file:{f['relative_path']}"
            self.add_node(file_node_id, f['relative_path'], "file", {"line_count": f['line_count']})

            # Add symbol nodes
            symbols = indexer.get_file_symbols(repo_id, f['relative_path'])
            for sym in symbols:
                sym_node_id = f"symbol:{sym['name']}"
                self.add_node(
                    sym_node_id,
                    sym['name'],
                    sym['symbol_type'],
                    {
                        "file": f['relative_path'],
                        "start_line": sym['start_line'],
                        "end_line": sym['end_line'],
                        "parent_class": sym['parent_class']
                    }
                )
                # Connect symbol to file
                self.add_edge(file_node_id, sym_node_id, "CONTAINS")

        # 2. Add caller-callee edges
        with indexer._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT c.caller_symbol, c.callee_symbol, f.relative_path
                FROM calls c
                JOIN files f ON c.file_id = f.id
                WHERE c.repo_id = ?
                """,
                (repo_id,)
            )
            calls = cursor.fetchall()
            for call in calls:
                callee_id = f"symbol:{call['callee_symbol']}"
                if callee_id in self.nodes:
                    # Search if caller node exists, otherwise link from file
                    caller_id = f"symbol:{call['caller_symbol']}"
                    source_id = caller_id if caller_id in self.nodes else f"file:{call['relative_path']}"
                    self.add_edge(source_id, callee_id, "CALLS")

    def trace_call_chain(self, start_symbol: str, max_depth: int = 4) -> List[Dict[str, Any]]:
        """Performs Depth-First Search (DFS) to trace execution flow starting from a symbol."""
        start_id = f"symbol:{start_symbol}"
        if start_id not in self.nodes:
            return []

        chain = []
        visited = set()

        def dfs(curr_id: str, depth: int, path: List[str]):
            if depth > max_depth or curr_id in visited:
                return
            visited.add(curr_id)

            curr_node = self.nodes[curr_id]
            chain.append({
                "node": curr_node,
                "depth": depth,
                "path": list(path)
            })

            for edge in self.adjacency.get(curr_id, []):
                target_id = edge["target"]
                dfs(target_id, depth + 1, path + [curr_node["label"]])

        dfs(start_id, 0, [])
        return chain

    def get_impact_analysis(self, symbol_name: str) -> Dict[str, Any]:
        """Calculates upstream callers and dependent entities affected if a symbol changes."""
        sym_id = f"symbol:{symbol_name}"
        if sym_id not in self.nodes:
            return {"direct_callers": [], "affected_files": [], "total_affected": 0}

        direct_callers = []
        affected_files = set()

        for edge in self.reverse_adjacency.get(sym_id, []):
            source_node = self.nodes.get(edge["source"])
            if source_node:
                direct_callers.append(source_node["label"])
                file_path = source_node["metadata"].get("file")
                if file_path:
                    affected_files.add(file_path)

        return {
            "target_symbol": symbol_name,
            "direct_callers": direct_callers,
            "affected_files": list(affected_files),
            "total_affected": len(direct_callers)
        }

    def get_incoming_edges(self, target_symbol: str) -> List[str]:
        """Returns a list of caller symbols that depend on the target."""
        sym_id = f"symbol:{target_symbol}"
        if sym_id not in self.nodes:
            sym_id = f"file:{target_symbol}"
            if sym_id not in self.nodes:
                return []
        
        callers = []
        for edge in self.reverse_adjacency.get(sym_id, []):
            source_node = self.nodes.get(edge["source"])
            if source_node:
                callers.append(source_node["label"])
        return callers

    def get_outgoing_edges(self, source_symbol: str) -> List[str]:
        """Returns a list of callee symbols that the source depends on."""
        sym_id = f"symbol:{source_symbol}"
        if sym_id not in self.nodes:
            sym_id = f"file:{source_symbol}"
            if sym_id not in self.nodes:
                return []
        
        callees = []
        for edge in self.adjacency.get(sym_id, []):
            target_node = self.nodes.get(edge["target"])
            if target_node:
                callees.append(target_node["label"])
        return callees

    def to_dict(self) -> Dict[str, Any]:
        """Exports graph structure for interactive visualization dashboard."""
        nodes_list = list(self.nodes.values())
        edges_list = []
        for src, targets in self.adjacency.items():
            for t in targets:
                edges_list.append({
                    "source": src,
                    "target": t["target"],
                    "relationship": t["relationship"]
                })
        return {"nodes": nodes_list, "edges": edges_list}
