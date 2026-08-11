import os
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

from app.api.main import app, ACTIVE_INDEXERS, ACTIVE_GRAPHS, ACTIVE_VECTORS, ACTIVE_METADATA
from app.indexer import StructuralIndex
from app.parser import analyze_file
from app.graph import CodeGraph
from app.vector_store import VectorStore
from app.chunker import CodeChunker

client = TestClient(app)

class TestRetrievalValidation(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.addCleanup(os.system, f"rm -rf {self.temp_dir}")
        
        # Create a mock repository in temp_dir representing "Multi-Agent Debate System"
        self.repo_dir = Path(self.temp_dir) / "multi_agent_repo"
        self.repo_dir.mkdir()
        
        py_file = self.repo_dir / "backend" / "orchestrator.py"
        py_file.parent.mkdir(parents=True, exist_ok=True)
        py_file.write_text(
            "class WorkflowOrchestrator:\n"
            "    def __init__(self):\n"
            "        pass\n\n"
            "    def orchestrate_workflow(self):\n"
            "        return True\n"
        )
        
        # Inject this mock repo directly into the backend state
        analysis = analyze_file(py_file, repo_root=self.repo_dir)
        db_path = self.repo_dir / "index.db"
        indexer = StructuralIndex(db_path)
        repo_id = "test-retrieval-repo"
        
        indexer.index_repository(repo_id, "https://github.com/test/debate.git", "debate", self.repo_dir, [analysis])
        
        graph = CodeGraph()
        graph.build_from_index(indexer, repo_id)
        
        chunker = CodeChunker()
        all_chunks = chunker.chunk_analyzed_file(analysis)
        
        # Maliciously add a chunk that looks like a "Codebase.Intel" internal file to test strict validation
        all_chunks.append({
            "file_path": "app/api/main.py",
            "symbol_name": "search_and_qa",
            "symbol_type": "function",
            "start_line": 250,
            "end_line": 280,
            "source_code": "def search_and_qa(): return 'leaked orchestration code'"
        })
        
        vector_store = VectorStore()
        vector_store.add_chunks(all_chunks)
        
        ACTIVE_INDEXERS[repo_id] = indexer
        ACTIVE_GRAPHS[repo_id] = graph
        ACTIVE_VECTORS[repo_id] = vector_store
        ACTIVE_METADATA[repo_id] = {
            "repo_id": repo_id,
            "repo_name": "debate",
            "url": "https://github.com/test/debate.git",
            "total_files": 1,
            "workspace_dir": str(self.repo_dir)
        }
        
        self.repo_id = repo_id

    def test_semantic_expansion_orchestration(self):
        # 1. "explain orchestration" -> finds orchestrator.py (Testing difflib expansion)
        res = client.post("/api/search", json={"repo_id": self.repo_id, "query": "explain orchestration"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        
        if "Insufficient repository evidence" in data["answer"]:
            print(f"DEBUG DATA: {data}")
            
        self.assertNotIn("Insufficient repository evidence", data["answer"])
        self.assertTrue(any("backend/orchestrator.py" in c["citation"] for c in data["citations"]), "Orchestrator file not found via 'orchestration'")
        
        # 2. "how does the orchestrator work?" -> finds orchestrator.py
        res2 = client.post("/api/search", json={"repo_id": self.repo_id, "query": "how does the orchestrator work?"})
        self.assertEqual(res2.status_code, 200)
        self.assertTrue(any("backend/orchestrator.py" in c["citation"] for c in res2.json()["citations"]))
        
        # 3. "explain workflow" -> finds workflow orchestration code
        res3 = client.post("/api/search", json={"repo_id": self.repo_id, "query": "explain workflow"})
        self.assertEqual(res3.status_code, 200)
        self.assertTrue(any("backend/orchestrator.py" in c["citation"] for c in res3.json()["citations"]))
        
    def test_nonexistent_concept_fails(self):
        # 4. nonexistent concept -> returns insufficient evidence
        res = client.post("/api/search", json={"repo_id": self.repo_id, "query": "explain quantum hyperdrive matrix"})
        self.assertEqual(res.status_code, 200)
        self.assertIn("Insufficient repository evidence", res.json()["answer"])
        
    def test_strict_isolation_and_validation(self):
        # 5. ensure Codebase.Intel's own files are never returned
        # (even if injected into the vector store maliciously, as we did in setUp)
        res = client.post("/api/search", json={"repo_id": self.repo_id, "query": "search_and_qa orchestration"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        
        # Assert app/api/main.py is NOT returned, despite matching the vector store term
        for c in data.get("citations", []):
            self.assertNotEqual(c["citation"], "app/api/main.py", "Leaked Codebase.Intel file!")
            
        # 6, 7, 8. Verify every citation belongs to active repository, exists, and has valid lines
        for c in data.get("citations", []):
            self.assertTrue(c["citation"].startswith("backend/orchestrator.py"))
            # The symbol name should exist
            syms = ACTIVE_INDEXERS[self.repo_id].get_symbol_definitions(self.repo_id, c["symbol_name"])
            self.assertTrue(len(syms) > 0)
            sym = syms[0]
            self.assertEqual(sym["relative_path"], "backend/orchestrator.py")
            self.assertTrue(sym["start_line"] > 0)
            self.assertTrue(sym["end_line"] >= sym["start_line"])
            
        # Check investigation steps match requested trace
        steps = data["investigation_steps"]
        step_names = [s["step"] for s in steps]
        self.assertIn("Candidate Symbols", step_names)
        self.assertIn("Validated Repository Symbols", step_names)
        self.assertIn("Code Evidence", step_names)

if __name__ == "__main__":
    unittest.main()
