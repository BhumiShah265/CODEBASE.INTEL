import ast
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_file(file_path: str | Path) -> ast.AST:
    """Parses a Python source file into an Abstract Syntax Tree (AST)."""
    abs_path = Path(file_path).expanduser().resolve()
    if not abs_path.exists() or not abs_path.is_file():
        raise FileNotFoundError(f"File not found or invalid: {abs_path}")
    with open(abs_path, "r", encoding="utf-8", errors="replace") as file:
        source_code = file.read()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source_code, filename=str(abs_path))


def extract_functions(tree: ast.AST) -> List[str]:
    """Returns a deduplicated list of function and method names found in the AST."""
    functions = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.add(node.name)
    return sorted(list(functions))


def extract_imports(tree: ast.AST) -> List[str]:
    """Returns a deduplicated list of import strings for all imported modules and symbols."""
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                imports.add(f"{module}.{alias.name}" if module else alias.name)
    return sorted(list(imports))


def extract_classes(tree: ast.AST) -> List[str]:
    """Returns a deduplicated list of class names defined in the AST."""
    classes = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            classes.add(node.name)
    return sorted(list(classes))


def extract_calls(tree: ast.AST) -> List[str]:
    """Returns a deduplicated list of function and method call names made within the AST."""
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)
    return sorted(list(calls))


def extract_detailed_symbols(tree: ast.AST, source_lines: List[str]) -> List[Dict[str, Any]]:
    """Extracts detailed symbol metadata (functions, methods, classes) with line ranges."""
    symbols = []
    seen_symbol_keys = set()

    def get_source_segment(start_line: int, end_line: int) -> str:
        return "\n".join(source_lines[start_line - 1:end_line])

    class SymbolVisitor(ast.NodeVisitor):
        def __init__(self):
            self.current_class: Optional[str] = None

        def visit_ClassDef(self, node: ast.ClassDef):
            start_line = getattr(node, "lineno", 1)
            end_line = getattr(node, "end_lineno", start_line)
            docstring = ast.get_docstring(node) or ""
            bases = [b.id for b in node.bases if isinstance(b, ast.Name)]

            key = (node.name, "class", None, start_line)
            if key not in seen_symbol_keys:
                seen_symbol_keys.add(key)
                symbols.append({
                    "name": node.name,
                    "type": "class",
                    "parent_class": None,
                    "start_line": start_line,
                    "end_line": end_line,
                    "docstring": docstring,
                    "bases": bases,
                    "source_code": get_source_segment(start_line, end_line)
                })

            prev_class = self.current_class
            self.current_class = node.name
            self.generic_visit(node)
            self.current_class = prev_class

        def visit_FunctionDef(self, node: ast.FunctionDef):
            self._visit_func(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
            self._visit_func(node)

        def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef):
            start_line = getattr(node, "lineno", 1)
            end_line = getattr(node, "end_lineno", start_line)
            docstring = ast.get_docstring(node) or ""
            symbol_type = "method" if self.current_class else "function"

            key = (node.name, symbol_type, self.current_class, start_line)
            if key not in seen_symbol_keys:
                seen_symbol_keys.add(key)
                symbols.append({
                    "name": node.name,
                    "type": symbol_type,
                    "parent_class": self.current_class,
                    "start_line": start_line,
                    "end_line": end_line,
                    "docstring": docstring,
                    "bases": [],
                    "source_code": get_source_segment(start_line, end_line)
                })

            self.generic_visit(node)

    visitor = SymbolVisitor()
    visitor.visit(tree)
    return symbols


def analyze_file(file_path: str | Path, repo_root: Optional[str | Path] = None) -> Dict[str, Any]:
    """Analyzes a Python file, returning repository-relative path, deduplicated summaries, and detailed AST symbols."""
    abs_path = Path(file_path).expanduser().resolve()
    if not abs_path.exists() or not abs_path.is_file():
        raise FileNotFoundError(f"File not found or invalid: {abs_path}")
    
    if repo_root:
        root_path = Path(repo_root).expanduser().resolve()
        try:
            rel_path_str = os.path.relpath(abs_path, root_path)
        except ValueError:
            rel_path_str = str(abs_path)
    else:
        rel_path_str = str(abs_path)

    with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
        source_code = f.read()

    source_lines = source_code.splitlines()
    
    # Bypass AST parsing for Markdown and Text files
    if abs_path.suffix.lower() in [".md", ".txt"]:
        return {
            "file": rel_path_str,
            "full_path": str(abs_path),
            "source_code": source_code,
            "functions": [],
            "classes": [],
            "imports": [],
            "calls": [],
            "symbols": [],
            "line_count": len(source_lines)
        }

    try:
        tree = ast.parse(source_code, filename=str(abs_path))
        detailed_symbols = extract_detailed_symbols(tree, source_lines)
        functions = extract_functions(tree)
        classes = extract_classes(tree)
        imports = extract_imports(tree)
        calls = extract_calls(tree)

        # Extract detailed caller-callee relationships
        class CallVisitor(ast.NodeVisitor):
            def __init__(self):
                self.current_function = "file_scope"
                self.calls_list = []

            def visit_ClassDef(self, node: ast.ClassDef):
                prev_func = self.current_function
                self.current_function = f"class:{node.name}"
                self.generic_visit(node)
                self.current_function = prev_func

            def visit_FunctionDef(self, node: ast.FunctionDef):
                prev_func = self.current_function
                self.current_function = node.name
                self.generic_visit(node)
                self.current_function = prev_func

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
                prev_func = self.current_function
                self.current_function = node.name
                self.generic_visit(node)
                self.current_function = prev_func

            def visit_Call(self, node: ast.Call):
                callee = None
                if isinstance(node.func, ast.Name):
                    callee = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    callee = node.func.attr
                if callee:
                    self.calls_list.append({"caller": self.current_function, "callee": callee})
                self.generic_visit(node)

        visitor = CallVisitor()
        visitor.visit(tree)
        detailed_calls = visitor.calls_list
    except SyntaxError:
        tree = None
        detailed_symbols = []
        functions = []
        classes = []
        imports = []
        calls = []
        detailed_calls = []

    return {
        "file": rel_path_str,
        "full_path": str(abs_path),
        "source_code": source_code,
        "functions": functions,
        "classes": classes,
        "imports": imports,
        "calls": calls,
        "detailed_calls": detailed_calls,
        "symbols": detailed_symbols,
        "line_count": len(source_lines)
    }