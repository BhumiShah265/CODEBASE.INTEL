import os
import unittest
import tempfile
import shutil
from pathlib import Path
from fastapi.testclient import TestClient

from app.api.main import app, ACTIVE_INDEXERS, ACTIVE_GRAPHS, ACTIVE_VECTORS, ACTIVE_METADATA
from app.indexer import StructuralIndex
from app.parser import analyze_file
from app.graph import CodeGraph
from app.vector_store import VectorStore
from app.chunker import CodeChunker


class TestChangeImpactFlow(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)
        self.temp_dir = tempfile.mkdtemp()
        self.repo_dir = Path(self.temp_dir) / "sentry_repo"
        self.repo_dir.mkdir()
        # Create mock app.py matching SENTRY repo
        self.app_file = self.repo_dir / "app.py"
        self.app_file.write_text("""
def index():
    # Route for authentication dashboard
    return "dashboard"

def download_version(version_id):
    # Downloads a specific version
    h = get_file_hash(version_id)
    return "downloaded " + h

def restore_version(version_id):
    # Restores a version using decompress_file
    decompress_file(version_id)
    return "restored"

def get_file_hash(version_id):
    # Computes file hash
    return "hash123"

def decompress_file(version_id):
    # Decompresses gzip file
    return "decompressed"
""")

        # Create README.md
        self.readme_file = self.repo_dir / "README.md"
        self.readme_file.write_text("""# Sentry Test Repo
This is a test repository for sentry.
It implements version downloading and restoring.
""")

        # Parse and index
        analysis_app = analyze_file(self.app_file, repo_root=self.repo_dir)
        analysis_readme = analyze_file(self.readme_file, repo_root=self.repo_dir)
        
        self.db_path = self.repo_dir / "index.db"
        self.indexer = StructuralIndex(self.db_path)
        self.repo_id = "sentry-test-repo"

        self.indexer.index_repository(
            self.repo_id,
            "https://github.com/test/sentry.git",
            "sentry",
            self.repo_dir,
            [analysis_app, analysis_readme]
        )

        self.graph = CodeGraph()
        self.graph.build_from_index(self.indexer, self.repo_id)

        self.chunker = CodeChunker()
        chunks_app = self.chunker.chunk_analyzed_file(analysis_app)
        chunks_readme = self.chunker.chunk_analyzed_file(analysis_readme)

        self.vector_store = VectorStore()
        self.vector_store.add_chunks(chunks_app + chunks_readme)

        ACTIVE_INDEXERS[self.repo_id] = self.indexer
        ACTIVE_GRAPHS[self.repo_id] = self.graph
        ACTIVE_VECTORS[self.repo_id] = self.vector_store
        ACTIVE_METADATA[self.repo_id] = {
            "repo_id": self.repo_id,
            "repo_name": "sentry",
            "url": "https://github.com/test/sentry.git",
            "total_files": 2,
            "workspace_dir": str(self.repo_dir)
        }

    def tearDown(self):
        shutil.rmtree(self.temp_dir)
        if self.repo_id in ACTIVE_INDEXERS:
            del ACTIVE_INDEXERS[self.repo_id]
        if self.repo_id in ACTIVE_GRAPHS:
            del ACTIVE_GRAPHS[self.repo_id]
        if self.repo_id in ACTIVE_VECTORS:
            del ACTIVE_VECTORS[self.repo_id]
        if self.repo_id in ACTIVE_METADATA:
            del ACTIVE_METADATA[self.repo_id]

    def test_query_this_file_resolves(self):
        # A. User selects/views app.py -> Expected: Target File = app.py
        res = self.client.post("/api/search", json={
            "repo_id": self.repo_id,
            "query": "What happens if I modify this file?",
            "context": {
                "selected_file": "app.py",
                "selected_symbol": None,
                "current_view": "files"
            }
        })
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertNotIn("I could not resolve which file", data["answer"])
        self.assertIn("app.py", data["answer"])
        self.assertIn("index", data["answer"])
        self.assertIn("download_version", data["answer"])
        
        # Verify step traces
        steps = [s["step"] for s in data["investigation_steps"]]
        self.assertIn("Query Intent", steps)
        self.assertIn("Target File", steps)
        self.assertIn("Repository Symbols", steps)
        self.assertIn("Callers & Callees", steps)
        self.assertIn("Dependency Graph", steps)
        self.assertIn("Code Evidence", steps)

    def test_query_this_file_readme_resolves(self):
        # B. User selects README.md -> Expected: Target File = README.md
        res = self.client.post("/api/search", json={
            "repo_id": self.repo_id,
            "query": "What happens if I modify this file?",
            "context": {
                "selected_file": "README.md",
                "selected_symbol": None,
                "current_view": "files"
            }
        })
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertNotIn("I could not resolve which file", data["answer"])
        self.assertIn("README.md", data["answer"])

    def test_query_explicit_app_py(self):
        # C. Query: "What happens if I modify app.py?" -> Expected: Target File = app.py regardless of UI selection
        res = self.client.post("/api/search", json={
            "repo_id": self.repo_id,
            "query": "What happens if I modify app.py?",
            "context": {
                "selected_file": "README.md",
                "selected_symbol": None,
                "current_view": "files"
            }
        })
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("app.py", data["answer"])
        self.assertIn("index", data["answer"])

    def test_query_explicit_restore_version(self):
        # D. Query: "What happens if I modify restore_version()?" -> Expected: Target Symbol = restore_version, Target File = app.py
        res = self.client.post("/api/search", json={
            "repo_id": self.repo_id,
            "query": "What happens if I modify restore_version()?",
            "context": {
                "selected_file": "README.md",
                "selected_symbol": None,
                "current_view": "files"
            }
        })
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("restore_version", data["answer"])
        self.assertIn("decompress_file", data["answer"])

    def test_query_this_function_resolves(self):
        # E. Query: "What does this function do?" -> Expected: Resolve currently selected/viewed function (restore_version)
        res = self.client.post("/api/search", json={
            "repo_id": self.repo_id,
            "query": "What does this function do?",
            "context": {
                "selected_file": "app.py",
                "selected_symbol": "restore_version",
                "current_view": "files"
            }
        })
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertNotIn("I could not resolve which file", data["answer"])
        self.assertIn("restore_version", data["answer"])

    def test_unresolved_pronoun_fails_gracefully(self):
        # F. No selected file -> Expected: Ask for clarification instead of guessing README.md
        res = self.client.post("/api/search", json={
            "repo_id": self.repo_id,
            "query": "What happens if I modify this file?",
            "context": {
                "selected_file": None,
                "selected_symbol": None,
                "current_view": "files"
            }
        })
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("I could not resolve which file or symbol", data["answer"])
        
        # Verify failed steps show ✗ (status = fail)
        failed_step = [s for s in data["investigation_steps"] if s["step"] == "Target File"][0]
        self.assertEqual(failed_step["status"], "fail")

    def test_query_implementation_lookup(self):
        res = self.client.post("/api/search", json={
            "repo_id": self.repo_id,
            "query": "Where is authentication implemented?"
        })
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("index", data["answer"])


if __name__ == "__main__":
    unittest.main()
