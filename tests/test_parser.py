import tempfile
import unittest
from pathlib import Path
from app.parser import parse_file, analyze_file, extract_functions, extract_classes, extract_imports, extract_calls


class TestParser(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False)
        self.code = '''
import os
from math import sqrt

class Calculator:
    """A simple math calculator class."""
    def add(self, a, b):
        return a + b

    def calculate_root(self, val):
        result = sqrt(val)
        print("Root:", result)
        return result

def main():
    calc = Calculator()
    calc.add(2, 3)
    calc.calculate_root(16)

if __name__ == "__main__":
    main()
'''
        self.temp_file.write(self.code)
        self.temp_file.close()

    def tearDown(self):
        Path(self.temp_file.name).unlink(missing_ok=True)

    def test_analyze_file(self):
        analysis = analyze_file(self.temp_file.name)
        
        self.assertIn("Calculator", analysis["classes"])
        self.assertIn("add", analysis["functions"])
        self.assertIn("calculate_root", analysis["functions"])
        self.assertIn("main", analysis["functions"])
        self.assertIn("math.sqrt", analysis["imports"])
        self.assertIn("sqrt", analysis["calls"])
        
        symbols = {s["name"]: s for s in analysis["symbols"]}
        self.assertEqual(symbols["Calculator"]["type"], "class")
        self.assertEqual(symbols["add"]["type"], "method")
        self.assertEqual(symbols["add"]["parent_class"], "Calculator")
        self.assertEqual(symbols["main"]["type"], "function")


if __name__ == "__main__":
    unittest.main()
