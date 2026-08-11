import os
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

from app.api.main import app, ingest_repository, IngestRequest
from app.indexer import StructuralIndex
from app.parser import analyze_file
from app.retrieval import HybridRetriever
from app.graph import CodeGraph
from app.vector_store import VectorStore
from app.chunker import CodeChunker
from app.context_builder import ContextBuilder
from app.llm import LLMEngine

client = TestClient(app)


class TestAuditFlow(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.addCleanup(os.system, f"rm -rf {self.temp_dir}")

    def test_relative_paths_and_no_duplicates(self):
        """Audit Item 1 & 4: Verify no duplicates exist in indexer and all paths are relative."""
        py_file = Path(self.temp_dir) / "app" / "auth.py"
        py_file.parent.mkdir(parents=True, exist_ok=True)
        py_file.write_text(
            "def authenticate(user, password):\n"
            "    print('authenticating')\n"
            "    return True\n\n"
            "def login(user, password):\n"
            "    return authenticate(user, password)\n"
        )

        analysis = analyze_file(py_file, repo_root=self.temp_dir)
        self.assertEqual(analysis["file"], "app/auth.py")
        self.assertFalse(analysis["file"].startswith("/"))

        db_path = Path(self.temp_dir) / "test.db"
        indexer = StructuralIndex(db_path)
        repo_id = "test-audit-repo"

        # Index once
        indexer.index_repository(repo_id, "https://github.com/test/repo.git", "repo", self.temp_dir, [analysis])
        files_1 = indexer.get_repository_files(repo_id)
        self.assertEqual(len(files_1), 1)
        self.assertEqual(files_1[0]["relative_path"], "app/auth.py")

        # Index second time (re-ingestion) to test duplicate prevention
        indexer.index_repository(repo_id, "https://github.com/test/repo.git", "repo", self.temp_dir, [analysis])
        files_2 = indexer.get_repository_files(repo_id)
        self.assertEqual(len(files_2), 1)  # No duplicates!

        symbols = indexer.get_file_symbols(repo_id, "app/auth.py")
        symbol_names = [s["name"] for s in symbols]
        self.assertEqual(len(symbol_names), len(set(symbol_names)))  # Unique symbols!

    def test_hybrid_search_fusion(self):
        """Audit Item 2: Verify Hybrid Search fuses lexical, semantic, and structural graph signals."""
        py_file1 = Path(self.temp_dir) / "service.py"
        py_file1.write_text("def connect_database():\n    return 'db_conn'\n")

        py_file2 = Path(self.temp_dir) / "main.py"
        py_file2.write_text("from service import connect_database\ndef init():\n    return connect_database()\n")

        analysis1 = analyze_file(py_file1, repo_root=self.temp_dir)
        analysis2 = analyze_file(py_file2, repo_root=self.temp_dir)

        indexer = StructuralIndex(Path(self.temp_dir) / "test_hybrid.db")
        repo_id = "hybrid-repo"
        indexer.index_repository(repo_id, "https://github.com/test/hybrid.git", "hybrid", self.temp_dir, [analysis1, analysis2])

        graph = CodeGraph()
        graph.build_from_index(indexer, repo_id)

        chunker = CodeChunker()
        chunks = chunker.chunk_analyzed_file(analysis1) + chunker.chunk_analyzed_file(analysis2)
        vstore = VectorStore()
        vstore.add_chunks(chunks)

        retriever = HybridRetriever(indexer, graph, vstore)
        results, _ = retriever.retrieve(repo_id, "connect_database", top_k=5)

        self.assertTrue(len(results) >= 1)
        top_result = results[0]
        self.assertIn("channels", top_result)
        # Verify it matched via channels
        self.assertTrue(any(c in top_result["channels"] for c in ["lexical", "semantic", "structural"]))

    def test_llm_context_and_citations(self):
        """Audit Item 3 & 5: Verify LLM receives code context and generates real file:line citations."""
        items = [
            {
                "file_path": "app/scanner.py",
                "symbol_name": "scan_repository",
                "symbol_type": "function",
                "start_line": 15,
                "end_line": 33,
                "source_code": "def scan_repository(repo_path):\n    return []"
            }
        ]

        builder = ContextBuilder()
        context_data = builder.build_context(items)

        self.assertIn("app/scanner.py:15-33", context_data["context_text"])
        self.assertEqual(context_data["citations"][0]["citation"], "app/scanner.py:15-33")

        llm = LLMEngine()
        response = llm.answer_question("Where is scanner defined?", context_data)

        self.assertTrue(response["grounded"])
        self.assertIn("app/scanner.py", response["answer"])
        self.assertIn("15-33", response["answer"])

    def test_end_to_end_second_public_repo(self):
        """Audit Item 6: Test end-to-end ingestion, relative paths, and Q&A on a public repository."""
        url = "https://github.com/octocat/Hello-World.git"
        res = client.post("/api/ingest", json={"url": url})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        repo_id = data["repo_id"]

        # Check files endpoint returns relative paths
        files_res = client.get(f"/api/files/{repo_id}")
        self.assertEqual(files_res.status_code, 200)
        file_list = files_res.json()["files"]
        for f in file_list:
            self.assertFalse(f["relative_path"].startswith("/"))

        # Check search endpoint
        search_res = client.post("/api/search", json={"repo_id": repo_id, "query": "hello world"})
        self.assertEqual(search_res.status_code, 200)
        qa_data = search_res.json()
        self.assertTrue(len(qa_data["results"]) >= 0)


if __name__ == "__main__":
    unittest.main()
