import tempfile
import unittest
from pathlib import Path
from app.indexer import StructuralIndex
from app.parser import analyze_file


class TestIndexer(unittest.TestCase):
    def setUp(self):
        self.db_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_file.close()
        self.indexer = StructuralIndex(self.db_file.name)

        self.py_file = tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False)
        self.code = '''
from database import get_db

def authenticate(username, password):
    db = get_db()
    return db.verify(username, password)
'''
        self.py_file.write(self.code)
        self.py_file.close()

    def tearDown(self):
        Path(self.db_file.name).unlink(missing_ok=True)
        Path(self.py_file.name).unlink(missing_ok=True)

    def test_indexing_and_querying(self):
        file_analysis = analyze_file(self.py_file.name)
        repo_id = "test-repo-123"
        repo_dir = str(Path(self.py_file.name).parent)

        self.indexer.index_repository(
            repo_id=repo_id,
            repo_url="https://github.com/test/repo",
            repo_name="test-repo",
            local_path=repo_dir,
            analyzed_files=[file_analysis]
        )

        # Query symbol definition
        symbols = self.indexer.get_symbol_definitions(repo_id, "authenticate")
        self.assertEqual(len(symbols), 1)
        self.assertEqual(symbols[0]["name"], "authenticate")
        self.assertEqual(symbols[0]["symbol_type"], "function")

        # Query calls
        callers = self.indexer.get_callers(repo_id, "get_db")
        self.assertTrue(len(callers) >= 1)


if __name__ == "__main__":
    unittest.main()
