import re
from typing import Any, Dict, List, Set
from app.graph import CodeGraph
from app.indexer import StructuralIndex
from app.security import SecurityScanner
from app.vector_store import VectorStore


class HybridRetriever:
    """Hybrid Retrieval Engine combining lexical matching, vector similarity, and code graph traversal via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, indexer: StructuralIndex, graph: CodeGraph, vector_store: VectorStore):
        self.indexer = indexer
        self.graph = graph
        self.vector_store = vector_store

    def retrieve(self, repo_id: str, query: str, top_k: int = 5):
        """Performs lexical, semantic, and structural graph retrieval, fusing candidates using RRF."""
        query_cleaned = query.strip()
        if not query_cleaned:
            return [], {}

        # Intent Classification
        query_lower = query_cleaned.lower()
        
        intent_strategy = "implementation"
        if any(w in query_lower for w in ["explain project", "overview", "what does this project do"]):
            intent_strategy = "architecture"
        elif any(w in query_lower for w in ["explain", "how does", "where is", "what does"]):
            intent_strategy = "implementation"
        if any(w in query_lower for w in ["who calls", "what happens if", "trace", "find potential bugs", "impact"]):
            intent_strategy = "tracing"
            
        is_high_level = (intent_strategy == "architecture")        
        candidate_items: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = {}
        channel_matches: Dict[str, Set[str]] = {}

        def get_item_key(file_path: str, symbol_name: str, start_line: int) -> str:
            return f"{file_path}:{symbol_name}:{start_line}"

        # --- Channel 1: Lexical Search ---
        lexical_candidates = []
        exact_matches = self.indexer.get_symbol_definitions(repo_id, query_cleaned)
        lexical_candidates.extend(exact_matches)

        tokens = [t for t in re.findall(r'[A-Za-z0-9_]+', query_cleaned) if len(t) > 2]
        for token in tokens[:3]:
            matches = self.indexer.search_symbols_lexical(repo_id, token)
            for sym in matches:
                if not any(s['relative_path'] == sym['relative_path'] and s['name'] == sym['name'] for s in lexical_candidates):
                    lexical_candidates.append(sym)

        for rank, sym in enumerate(lexical_candidates, start=1):
            key = get_item_key(sym['relative_path'], sym['name'], sym['start_line'])
            if key not in candidate_items:
                candidate_items[key] = {
                    "file_path": sym["relative_path"], "symbol_name": sym["name"],
                    "symbol_type": sym["symbol_type"], "start_line": sym["start_line"],
                    "end_line": sym["end_line"], "source_code": sym["source_code"]
                }
                channel_matches[key] = set()
            channel_matches[key].add("lexical")
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (60.0 + rank))

        # --- Channel 2: Semantic Search ---
        semantic_results = self.vector_store.search(query_cleaned, top_k=top_k * 2)
        for rank, sem in enumerate(semantic_results, start=1):
            chunk = sem["chunk"]
            key = get_item_key(chunk["file_path"], chunk["symbol_name"], chunk["start_line"])
            if key not in candidate_items:
                candidate_items[key] = {
                    "file_path": chunk["file_path"], "symbol_name": chunk["symbol_name"],
                    "symbol_type": chunk.get("symbol_type", "module"), "start_line": chunk["start_line"],
                    "end_line": chunk["end_line"], "source_code": chunk["source_code"]
                }
                channel_matches[key] = set()
            channel_matches[key].add("semantic")
            
            # Boost README for high-level queries
            score_boost = 5.0 if (is_high_level and "readme" in chunk["file_path"].lower()) else 0.0
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (60.0 + rank)) + score_boost

        # --- Channel 3: Structural Search ---
        top_symbol_names = list(set([item["symbol_name"] for item in candidate_items.values() if item["symbol_name"] != "module"]))[:5]
        structural_candidates = []

        for sym_name in top_symbol_names:
            call_chain = self.graph.trace_call_chain(sym_name, max_depth=2)
            for node_info in call_chain:
                meta = node_info["node"].get("metadata", {})
                if "file" in meta and "start_line" in meta:
                    sym_defs = self.indexer.get_symbol_definitions(repo_id, node_info["node"]["label"])
                    structural_candidates.extend(sym_defs)

            callers = self.indexer.get_callers(repo_id, sym_name)
            for caller in callers[:3]:
                caller_syms = self.indexer.get_symbol_definitions(repo_id, caller["caller_symbol"])
                structural_candidates.extend(caller_syms)

        for rank, sym in enumerate(structural_candidates, start=1):
            key = get_item_key(sym['relative_path'], sym['name'], sym['start_line'])
            if key not in candidate_items:
                candidate_items[key] = {
                    "file_path": sym["relative_path"], "symbol_name": sym["name"],
                    "symbol_type": sym["symbol_type"], "start_line": sym["start_line"],
                    "end_line": sym["end_line"], "source_code": sym["source_code"]
                }
                channel_matches[key] = set()
            channel_matches[key].add("structural")
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (60.0 + rank))

        # --- Ranking & Strict Validation ---
        results = []
        valid_count = 0
        sorted_keys = sorted(candidate_items.keys(), key=lambda k: rrf_scores[k], reverse=True)

        for key in sorted_keys:
            item = candidate_items[key]
            
            # STRICT REQUIREMENT: Validate that the evidence exists in the active repository
            is_valid = False
            
            if item["symbol_name"] == "module":
                files = self.indexer.get_repository_files(repo_id)
                if any(f["relative_path"] == item["file_path"] for f in files):
                    is_valid = True
            else:
                sym_defs = self.indexer.get_symbol_definitions(repo_id, item["symbol_name"])
                for sym in sym_defs:
                    if sym["relative_path"] == item["file_path"]:
                        if item["start_line"] >= sym["start_line"] and item["end_line"] <= sym["end_line"]:
                            is_valid = True
                            break
            
            if is_valid:
                channels = sorted(list(channel_matches[key]))
                item["score"] = round(rrf_scores[key], 5)
                item["channels"] = channels
                item["match_reason"] = f"Matched via {', '.join(channels)} retrieval"
                item["source_code"] = SecurityScanner.redact_secrets(item["source_code"])
                results.append(item)
                valid_count += 1
                
            if valid_count >= top_k:
                break

        stats = {
            "lexical_count": len(lexical_candidates),
            "semantic_count": len(semantic_results),
            "structural_count": len(structural_candidates),
            "candidates_found": len(candidate_items),
            "validated_symbols": valid_count,
            "is_high_level": is_high_level,
            "intent_strategy": intent_strategy,
            "readme_found": any("readme" in item["file_path"].lower() for item in results)
        }

        return results, stats
