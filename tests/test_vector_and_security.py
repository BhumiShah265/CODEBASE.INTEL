import unittest
from app.vector_store import VectorStore
from app.security import SecurityScanner, SecurityError


class TestVectorStoreAndSecurity(unittest.TestCase):
    def test_vector_store_tokenization_and_search(self):
        chunks = [
            {
                "symbol_name": "authenticate_user",
                "symbol_type": "function",
                "source_code": "def authenticate_user(username, password):\n    return verify_hash(password)"
            },
            {
                "symbol_name": "connect_database",
                "symbol_type": "function",
                "source_code": "def connect_database(uri):\n    return create_engine(uri)"
            }
        ]

        store = VectorStore()
        store.add_chunks(chunks)
        results = store.search("authentication login password", top_k=1)

        self.assertTrue(len(results) >= 1)
        self.assertEqual(results[0]["chunk"]["symbol_name"], "authenticate_user")

    def test_security_secret_redaction(self):
        code_with_secret = 'AWS_SECRET_ACCESS_KEY = "AKIA1234567890ABCDEF"'
        redacted = SecurityScanner.redact_secrets(code_with_secret)
        self.assertNotIn("AKIA1234567890ABCDEF", redacted)
        self.assertIn("[REDACTED_AWS_ACCESS_KEY]", redacted)

    def test_security_path_traversal(self):
        base_dir = "/tmp/repo_workspace"
        unsafe_path = "/tmp/repo_workspace/../../etc/passwd"

        with self.assertRaises(SecurityError):
            SecurityScanner.validate_safe_path(unsafe_path, base_dir)


if __name__ == "__main__":
    unittest.main()
