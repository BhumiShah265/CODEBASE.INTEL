import tempfile
import unittest
from pathlib import Path
from app.graph import CodeGraph
from app.indexer import StructuralIndex
from app.parser import analyze_file


class TestCodeGraph(unittest.TestCase):
    def setUp(self):
        self.db_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_file.close()
        self.indexer = StructuralIndex(self.db_file.name)

        self.py_file = tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False)
        self.code = '''
def helper_func():
    return "helper"

def main_process():
    return helper_func()
'''
        self.py_file.write(self.code)
        self.py_file.close()

    def tearDown(self):
        Path(self.db_file.name).unlink(missing_ok=True)
        Path(self.py_file.name).unlink(missing_ok=True)

    def test_graph_building_and_impact(self):
        file_analysis = analyze_file(self.py_file.name)
        repo_id = "graph-test-repo"
        repo_dir = str(Path(self.py_file.name).parent)

        self.indexer.index_repository(
            repo_id=repo_id,
            repo_url="https://github.com/test/graph-repo",
            repo_name="graph-repo",
            local_path=repo_dir,
            analyzed_files=[file_analysis]
        )

        graph = CodeGraph()
        graph.build_from_index(self.indexer, repo_id)

        # Check call chain
        chain = graph.trace_call_chain("main_process")
        self.assertTrue(len(chain) >= 1)

        # Check impact analysis
        impact = graph.get_impact_analysis("helper_func")
        self.assertEqual(impact["target_symbol"], "helper_func")


if __name__ == "__main__":
    unittest.main()
