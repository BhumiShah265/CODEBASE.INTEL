import tempfile
import unittest
from pathlib import Path
from app.chunker import CodeChunker
from app.parser import analyze_file


class TestChunker(unittest.TestCase):
    def setUp(self):
        self.py_file = tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False)
        self.code = '''
def process_data(items):
    """Processes a list of items."""
    results = []
    for item in items:
        results.append(item * 2)
    return results
'''
        self.py_file.write(self.code)
        self.py_file.close()

    def tearDown(self):
        Path(self.py_file.name).unlink(missing_ok=True)

    def test_chunker(self):
        file_analysis = analyze_file(self.py_file.name)
        chunker = CodeChunker(max_lines_per_chunk=50)
        chunks = chunker.chunk_analyzed_file(file_analysis)

        self.assertTrue(len(chunks) >= 1)
        chunk = chunks[0]
        self.assertEqual(chunk["symbol_name"], "process_data")
        self.assertEqual(chunk["symbol_type"], "function")
        self.assertIn("def process_data", chunk["source_code"])


if __name__ == "__main__":
    unittest.main()
