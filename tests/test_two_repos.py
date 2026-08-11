import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)


class TestTwoRepositoriesIngestion(unittest.TestCase):
    def test_prime_agent_repository_ingestion(self):
        """Test ingestion on PrimeIntellect-ai/prime-agent (contains nested packages and __init__.py files)."""
        url = "https://github.com/PrimeIntellect-ai/prime-agent"
        res = client.post("/api/ingest", json={"url": url})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "success")
        self.assertTrue(data["total_files"] > 0)
        repo_id = data["repo_id"]

        # Check files list: verify all paths are relative and unique
        files_res = client.get(f"/api/files/{repo_id}")
        self.assertEqual(files_res.status_code, 200)
        file_list = files_res.json()["files"]
        rel_paths = [f["relative_path"] for f in file_list]

        # Verify relative paths & no duplicates
        self.assertEqual(len(rel_paths), len(set(rel_paths)), "Files table contains duplicate records!")
        for p in rel_paths:
            self.assertFalse(p.startswith("/"), f"Path should be relative, got: {p}")

    def test_hello_world_repository_zero_python_files(self):
        """Test ingestion on octocat/Hello-World (0 Python files, must handle gracefully)."""
        url = "https://github.com/octocat/Hello-World.git"
        res = client.post("/api/ingest", json={"url": url})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["total_files"], 0)
        repo_id = data["repo_id"]

        # Check overview & Q&A return graceful empty responses
        overview_res = client.get(f"/api/overview/{repo_id}")
        self.assertEqual(overview_res.status_code, 200)
        self.assertEqual(overview_res.json()["total_files"], 0)

        search_res = client.post("/api/search", json={"repo_id": repo_id, "query": "hello"})
        self.assertEqual(search_res.status_code, 200)
        self.assertIn("Insufficient repository evidence", search_res.json()["answer"])


if __name__ == "__main__":
    unittest.main()
