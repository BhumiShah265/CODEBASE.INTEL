import re
from typing import Any, Dict, List, Set, Optional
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

    def resolve_contextual_query(self, repo_id: str, query: str, active_file: Optional[str] = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Resolves contextual target file or symbol from query and UI context."""
        import os
        query_lower = query.lower()
        if hasattr(self.indexer, "get_repository_files"):
            repo_files = self.indexer.get_repository_files(repo_id)
        else:
            repo_files = []
        file_paths = [f["relative_path"] for f in repo_files]
        
        target_files = []
        target_symbols = []
        
        # 1. Explicit file mentioned in the query
        for f_path in file_paths:
            base_name = os.path.basename(f_path)
            if re.search(rf"\b{re.escape(f_path)}\b", query_lower) or re.search(rf"\b{re.escape(base_name)}\b", query_lower):
                target_files.append(f_path)
                
        # 2. Explicit symbol mentioned in the query
        query_tokens = re.findall(r'[A-Za-z0-9_]+', query)
        for token in query_tokens:
            if len(token) < 3 or token.lower() in [
                "this", "file", "code", "modify", "change", "what", "happens", "breaks",
                "class", "function", "module", "affect", "affected", "impact", "depend", "depends",
                "explain", "how", "does", "where", "is", "implemented", "readme"
            ]:
                continue
            defs = self.indexer.get_symbol_definitions(repo_id, token)
            if defs:
                target_symbols.append(token)

        # 3. Handle contextual pronouns ("this file", "this function", etc.)
        has_contextual_pronoun = any(
            p in query_lower for p in [
                "this file", "this function", "this class", "this module",
                "this code", "this component", "this implemented"
            ]
        ) or query_lower.strip() in [
            "explain this", "what does this do", "how does this work"
        ]

        resolved_via_context = False
        
        if has_contextual_pronoun or (not target_files and not target_symbols):
            selected_file = None
            selected_symbol = None
            if context:
                selected_file = context.get("selected_file")
                selected_symbol = context.get("selected_symbol")
            
            if not selected_file and active_file:
                selected_file = active_file
                
            # If query targets a file/module/code
            if any(p in query_lower for p in ["file", "module", "code"]):
                # Priority 2 & 3: Selected or viewed file
                if selected_file:
                    target_files.append(selected_file)
                    resolved_via_context = True
                # Priority 4: Current symbol's file
                elif selected_symbol:
                    sym_defs = self.indexer.get_symbol_definitions(repo_id, selected_symbol)
                    if sym_defs:
                        target_files.append(sym_defs[0]["relative_path"])
                        resolved_via_context = True
            
            # If query targets a function/class/component
            elif any(p in query_lower for p in ["function", "class", "component"]):
                if selected_symbol:
                    target_symbols.append(selected_symbol)
                    resolved_via_context = True
            
            # General contextual query (e.g. "What does this do?", "Explain this")
            else:
                if selected_symbol:
                    target_symbols.append(selected_symbol)
                    resolved_via_context = True
                elif selected_file:
                    target_files.append(selected_file)
                    resolved_via_context = True
                    
        target_files = list(set(target_files))
        target_symbols = list(set(target_symbols))
        
        # Rewrite the query by replacing the pronoun with the resolved target name
        resolved_query = query
        if resolved_via_context:
            if target_files:
                for pronoun in ["this file", "this module", "this code", "this"]:
                    resolved_query = re.sub(rf"\b{pronoun}\b", target_files[0], resolved_query, flags=re.IGNORECASE)
            elif target_symbols:
                for pronoun in ["this function", "this class", "this component", "this"]:
                    resolved_query = re.sub(rf"\b{pronoun}\b", target_symbols[0], resolved_query, flags=re.IGNORECASE)
                    
        return {
            "target_files": target_files,
            "target_symbols": target_symbols,
            "resolved_query": resolved_query,
            "resolved_via_context": resolved_via_context,
            "has_contextual_pronoun": has_contextual_pronoun
        }

    def retrieve(self, repo_id: str, query: str, top_k: int = 5, active_file: Optional[str] = None, context: Optional[Dict[str, Any]] = None):
        """Performs lexical, semantic, and structural graph retrieval, fusing candidates using RRF."""
        query_cleaned = query.strip()
        if not query_cleaned:
            return [], {}

        # Resolve target using our robust helper
        resolution = self.resolve_contextual_query(repo_id, query_cleaned, active_file, context)
        resolved_query = resolution["resolved_query"]
        query_lower = resolved_query.lower()
        
        intent_strategy = "implementation"
        if any(w in query_lower for w in [
            "what happens if i modify", "what happens if i change",
            "what breaks if i change", "what breaks if i modify",
            "what depends on", "what will be affected", "what is the impact of changing",
            "impact of changing", "depend on", "what happens if we modify", "what happens if we change",
            "what breaks if we change", "what breaks if we modify"
        ]):
            intent_strategy = "change_impact"
        elif any(w in query_lower for w in ["explain this project", "explain the project", "what does this project do", "give me an overview", "how does this project work", "describe this repository", "explain project", "overview"]):
            intent_strategy = "architecture"
        elif any(w in query_lower for w in ["explain", "how does", "where is", "what does"]):
            intent_strategy = "implementation"
        if any(w in query_lower for w in ["who calls", "what happens if", "trace", "find potential bugs", "impact"]):
            if intent_strategy != "change_impact":
                intent_strategy = "tracing"
            
        is_high_level = (intent_strategy == "architecture" or intent_strategy == "change_impact")
        
        # If change_impact, execute dedicated structural retrieval
        if intent_strategy == "change_impact":
            results, impact_stats = self._retrieve_change_impact(repo_id, resolved_query, active_file, context)
            stats = {
                "lexical_count": 0,
                "semantic_count": 0,
                "structural_count": len(results),
                "candidates_found": len(results),
                "validated_symbols": len(results),
                "is_high_level": True,
                "intent_strategy": "change_impact",
                "target_files": impact_stats.get("target_files", []),
                "target_symbols": impact_stats.get("target_symbols", []),
                "unresolved_context": impact_stats.get("unresolved_context", False),
                "readme_found": False
            }
            return results, stats

        candidate_items: Dict[str, Dict[str, Any]] = {}
        rrf_scores: Dict[str, float] = {}
        channel_matches: Dict[str, Set[str]] = {}

        def get_item_key(file_path: str, symbol_name: str, start_line: int) -> str:
            return f"{file_path}:{symbol_name}:{start_line}"

        # --- Channel 1: Lexical Search ---
        lexical_candidates = []
        exact_matches = self.indexer.get_symbol_definitions(repo_id, query_cleaned)
        lexical_candidates.extend(exact_matches)
        
        # If project overview, force include README.md
        if intent_strategy == "architecture":
            if hasattr(self.indexer, "get_repository_files"):
                files = self.indexer.get_repository_files(repo_id)
            else:
                files = []
            for f in files:
                if "readme" in f["relative_path"].lower():
                    try:
                        with open(f["full_path"], "r", encoding="utf-8") as rf:
                            content = rf.read()
                        # We inject a pseudo-symbol match for the README file
                        lexical_candidates.append({
                            "file_path": f["relative_path"],
                            "relative_path": f["relative_path"],
                            "name": "module",
                            "symbol_name": "module",
                            "symbol_type": "documentation",
                            "start_line": 1,
                            "end_line": len(content.splitlines()),
                            "source_code": content
                        })
                    except Exception:
                        pass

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
                if hasattr(self.indexer, "get_repository_files"):
                    files = self.indexer.get_repository_files(repo_id)
                    if any(f["relative_path"] == item["file_path"] for f in files):
                        is_valid = True
                else:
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

    def _retrieve_change_impact(self, repo_id: str, query: str, active_file: Optional[str] = None, context: Optional[Dict[str, Any]] = None):
        """Retrieves targeted structural evidence for CHANGE_IMPACT queries."""
        import os
        resolution = self.resolve_contextual_query(repo_id, query, active_file, context)
        target_files = resolution["target_files"]
        target_symbols = resolution["target_symbols"]
        
        # If target resolution completely failed, return immediately so main.py handles clarification
        if not target_files and not target_symbols:
            return [], {
                "target_files": [],
                "target_symbols": [],
                "unresolved_context": True
            }
            
        candidate_items = {}
        
        # 1. Fetch file chunks and their symbols, callers, callees
        for f_path in target_files:
            file_symbols = self.indexer.get_file_symbols(repo_id, f_path)
            
            # If no symbols defined inside the file, try to at least add a file-level pseudo-chunk
            # so the LLM gets some context
            if not file_symbols:
                for chunk in self.vector_store.chunks:
                    if chunk["file_path"] == f_path:
                        key = f"{f_path}:{chunk['symbol_name']}:{chunk['start_line']}"
                        candidate_items[key] = {
                            "file_path": f_path,
                            "symbol_name": chunk["symbol_name"],
                            "symbol_type": chunk.get("symbol_type", "module"),
                            "start_line": chunk["start_line"],
                            "end_line": chunk["end_line"],
                            "source_code": chunk["source_code"]
                        }
            
            for sym in file_symbols:
                key = f"{f_path}:{sym['name']}:{sym['start_line']}"
                candidate_items[key] = {
                    "file_path": f_path,
                    "symbol_name": sym["name"],
                    "symbol_type": sym["symbol_type"],
                    "start_line": sym["start_line"],
                    "end_line": sym["end_line"],
                    "source_code": sym["source_code"]
                }
                
                # Direct callers
                callers = self.indexer.get_callers(repo_id, sym["name"])
                for caller in callers:
                    caller_defs = self.indexer.get_symbol_definitions(repo_id, caller["caller_symbol"])
                    for cdef in caller_defs:
                        ckey = f"{cdef['relative_path']}:{cdef['name']}:{cdef['start_line']}"
                        candidate_items[ckey] = {
                            "file_path": cdef["relative_path"],
                            "symbol_name": cdef["name"],
                            "symbol_type": cdef["symbol_type"],
                            "start_line": cdef["start_line"],
                            "end_line": cdef["end_line"],
                            "source_code": cdef["source_code"]
                        }
                        
                # Callees from graph
                callees = self.graph.get_outgoing_edges(sym["name"])
                for callee in callees:
                    callee_defs = self.indexer.get_symbol_definitions(repo_id, callee)
                    for cdef in callee_defs:
                        ckey = f"{cdef['relative_path']}:{cdef['name']}:{cdef['start_line']}"
                        candidate_items[ckey] = {
                            "file_path": cdef["relative_path"],
                            "symbol_name": cdef["name"],
                            "symbol_type": cdef["symbol_type"],
                            "start_line": cdef["start_line"],
                            "end_line": cdef["end_line"],
                            "source_code": cdef["source_code"]
                        }

        # 2. Fetch symbol chunks, callers, callees
        for sym_name in target_symbols:
            sym_defs = self.indexer.get_symbol_definitions(repo_id, sym_name)
            for sym in sym_defs:
                key = f"{sym['relative_path']}:{sym['name']}:{sym['start_line']}"
                candidate_items[key] = {
                    "file_path": sym["relative_path"],
                    "symbol_name": sym["name"],
                    "symbol_type": sym["symbol_type"],
                    "start_line": sym["start_line"],
                    "end_line": sym["end_line"],
                    "source_code": sym["source_code"]
                }
                
                # Direct callers
                callers = self.indexer.get_callers(repo_id, sym_name)
                for caller in callers:
                    caller_defs = self.indexer.get_symbol_definitions(repo_id, caller["caller_symbol"])
                    for cdef in caller_defs:
                        ckey = f"{cdef['relative_path']}:{cdef['name']}:{cdef['start_line']}"
                        candidate_items[ckey] = {
                            "file_path": cdef["relative_path"],
                            "symbol_name": cdef["name"],
                            "symbol_type": cdef["symbol_type"],
                            "start_line": cdef["start_line"],
                            "end_line": cdef["end_line"],
                            "source_code": cdef["source_code"]
                        }
                        
                # Callees from graph
                callees = self.graph.get_outgoing_edges(sym_name)
                for callee in callees:
                    callee_defs = self.indexer.get_symbol_definitions(repo_id, callee)
                    for cdef in callee_defs:
                        ckey = f"{cdef['relative_path']}:{cdef['name']}:{cdef['start_line']}"
                        candidate_items[ckey] = {
                            "file_path": cdef["relative_path"],
                            "symbol_name": cdef["name"],
                            "symbol_type": cdef["symbol_type"],
                            "start_line": cdef["start_line"],
                            "end_line": cdef["end_line"],
                            "source_code": cdef["source_code"]
                        }
                        
        # Include README only as supporting context, NOT as the target
        readme_file = None
        if hasattr(self.indexer, "get_repository_files"):
            repo_files = self.indexer.get_repository_files(repo_id)
        else:
            repo_files = []
        for f in repo_files:
            if "readme" in f["relative_path"].lower():
                readme_file = f["relative_path"]
                break
        
        if readme_file and any(tf != readme_file for tf in target_files):
            for chunk in self.vector_store.chunks:
                if chunk["file_path"] == readme_file:
                    rkey = f"{readme_file}:readme_context:1"
                    candidate_items[rkey] = {
                        "file_path": readme_file,
                        "symbol_name": "README",
                        "symbol_type": "documentation",
                        "start_line": chunk["start_line"],
                        "end_line": chunk["end_line"],
                        "source_code": chunk["source_code"]
                    }

        results = []
        for item in candidate_items.values():
            item["score"] = 1.0
            item["channels"] = ["structural"]
            item["match_reason"] = "Matched via dependency impact traversal"
            item["source_code"] = SecurityScanner.redact_secrets(item["source_code"])
            results.append(item)
            
        return results, {
            "target_files": target_files,
            "target_symbols": target_symbols
        }
