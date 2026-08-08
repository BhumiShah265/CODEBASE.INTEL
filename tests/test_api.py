import unittest
from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)


class TestAPI(unittest.TestCase):
    def test_root_endpoint(self):
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"CODEBASE", response.content)

    def test_invalid_url_ingest(self):
        response = client.post("/api/ingest", json={"url": "not_a_valid_url"})
        self.assertEqual(response.status_code, 400)

    def test_not_found_session_overview(self):
        response = client.get("/api/overview/nonexistent_session")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
