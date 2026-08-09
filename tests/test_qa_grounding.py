import unittest
from typing import Dict, Any, List
from app.llm import LLMEngine
from app.retrieval import HybridRetriever
from app.indexer import StructuralIndex
from app.graph import CodeGraph
from app.vector_store import VectorStore

class MockLLMEngine(LLMEngine):
    def __init__(self):
        super().__init__(model_name="mock-model")
        self.client = None
    
    def mock_answer(self, query: str, context_data: Dict[str, Any], answer_text: str):
        answer_text = self._scrub_hallucinated_files(answer_text, context_data)
        
        citations = []
        for idx, item in enumerate(context_data.get("chunks", [])):
            file_path = item.get("file_path", "unknown")
            citations.append({
                "id": f"ref_{idx+1}",
                "citation": f"{file_path}:{item.get('start_line', 1)}-{item.get('end_line', 1)}",
                "file_path": file_path,
                "start_line": item.get('start_line', 1),
                "end_line": item.get('end_line', 1),
                "symbol_name": item.get("symbol_name") or "block"
            })
            
        return {
            "query": query,
            "answer": answer_text,
            "citations": citations,
            "grounded": len(citations) > 0
        }

class TestQAGrounding(unittest.TestCase):

    def test_zero_evidence_fallback(self):
        llm = LLMEngine(model_name="mock-model")
        llm.client = None
        result = llm.answer_question("Where is the user model?", {"chunks": [], "citations": []})
        self.assertIn("Insufficient codebase evidence", result["answer"])

    def test_wrong_evidence_scrubbing(self):
        llm = MockLLMEngine()
        context = {"chunks": [{"file_path": "app/main.py", "start_line": 1, "end_line": 10, "symbol_name": "app"}]}
        mock_text = "The routes are defined in `app/routes.py` and `backend/orchestrator.py`."
        result = llm.mock_answer("Explain routing", context, mock_text)
        self.assertIn("WARNING", result["answer"])
        self.assertIn("`app/routes.py`", result["answer"])
        
    def test_valid_evidence_no_warning(self):
        llm = MockLLMEngine()
        context = {"chunks": [{"file_path": "app/main.py", "start_line": 1, "end_line": 10, "symbol_name": "app"}]}
        mock_text = "The routes are defined in `app/main.py`."
        result = llm.mock_answer("Explain routing", context, mock_text)
        self.assertNotIn("WARNING", result["answer"])

    def test_allowed_files_prompt_injection(self):
        llm = LLMEngine(model_name="mock-model")
        prompt = llm._build_grounded_prompt("Explain app.py", {"chunks": [{"file_path": "app/main.py", "start_line": 1, "end_line": 10}]})
        self.assertIn("ALLOWED REPOSITORY FILES:\n- app/main.py", prompt)
        
    def test_architecture_query_routing(self):
        from app.retrieval import HybridRetriever
        class MockVector:
            def search(self, q, top_k): return [{"chunk": {"file_path": "README.md", "symbol_name": "module", "start_line": 1, "end_line": 100, "source_code": "Project overview"}}]
        class MockIndex:
            def get_symbol_definitions(self, r, q): return []
            def search_symbols_lexical(self, r, q): return []
            def get_callers(self, r, s): return []
        class MockGraph:
            def trace_call_chain(self, s, max_depth): return []
            
        retriever = HybridRetriever(MockIndex(), MockGraph(), MockVector())
        results, stats = retriever.retrieve("repo_123", "Explain project")
        self.assertEqual(stats["intent_strategy"], "architecture")
        self.assertTrue(stats["readme_found"])
        
    def test_implementation_query_routing(self):
        from app.retrieval import HybridRetriever
        class MockVector:
            def search(self, q, top_k): return [{"chunk": {"file_path": "app/auth.py", "symbol_name": "login", "start_line": 1, "end_line": 10, "source_code": "def login(): pass"}}]
        class MockIndex:
            def get_symbol_definitions(self, r, q): return []
            def search_symbols_lexical(self, r, q): return []
            def get_callers(self, r, s): return []
        class MockGraph:
            def trace_call_chain(self, s, max_depth): return []
            
        retriever = HybridRetriever(MockIndex(), MockGraph(), MockVector())
        results, stats = retriever.retrieve("repo_123", "How does auth work?")
        self.assertEqual(stats["intent_strategy"], "implementation")
        self.assertFalse(stats["readme_found"])

if __name__ == "__main__":
    unittest.main()
