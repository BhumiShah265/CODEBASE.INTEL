import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


class StructuralIndex:
    """SQLite-backed structural index for code entities, symbols, and relationships."""

    def __init__(self, db_path: str | Path = "codebase_index.db"):
        self.db_path = str(db_path)
        self.init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self):
        """Initializes database schema tables for repositories, files, symbols, imports, and calls."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.executescript("""
                CREATE TABLE IF NOT EXISTS repositories (
                    id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    name TEXT NOT NULL,
                    local_path TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_id TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    full_path TEXT NOT NULL,
                    language TEXT NOT NULL,
                    line_count INTEGER DEFAULT 0,
                    FOREIGN KEY(repo_id) REFERENCES repositories(id) ON DELETE CASCADE,
                    UNIQUE(repo_id, relative_path)
                );

                CREATE TABLE IF NOT EXISTS symbols (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_id TEXT NOT NULL,
                    file_id INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    symbol_type TEXT NOT NULL,
                    parent_class TEXT,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    docstring TEXT,
                    source_code TEXT,
                    FOREIGN KEY(repo_id) REFERENCES repositories(id) ON DELETE CASCADE,
                    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS imports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_id TEXT NOT NULL,
                    file_id INTEGER NOT NULL,
                    import_statement TEXT NOT NULL,
                    FOREIGN KEY(repo_id) REFERENCES repositories(id) ON DELETE CASCADE,
                    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_id TEXT NOT NULL,
                    file_id INTEGER NOT NULL,
                    caller_symbol TEXT,
                    callee_symbol TEXT NOT NULL,
                    FOREIGN KEY(repo_id) REFERENCES repositories(id) ON DELETE CASCADE,
                    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
                CREATE INDEX IF NOT EXISTS idx_symbols_repo ON symbols(repo_id);
                CREATE INDEX IF NOT EXISTS idx_files_repo_path ON files(repo_id, relative_path);
                CREATE INDEX IF NOT EXISTS idx_calls_callee ON calls(callee_symbol);
                CREATE INDEX IF NOT EXISTS idx_calls_caller ON calls(caller_symbol);
            """)
            conn.commit()
        finally:
            conn.close()

    def index_repository(
        self,
        repo_id: str,
        repo_url: str,
        repo_name: str,
        local_path: str | Path,
        analyzed_files: List[Dict[str, Any]]
    ):
        """Stores analyzed repository files, symbols, imports, and calls into SQLite after clearing stale data."""
        local_path_str = str(Path(local_path).resolve())
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            # Clean up old records for this repo_id to prevent duplicates on re-indexing
            cursor.execute("DELETE FROM calls WHERE repo_id = ?", (repo_id,))
            cursor.execute("DELETE FROM imports WHERE repo_id = ?", (repo_id,))
            cursor.execute("DELETE FROM symbols WHERE repo_id = ?", (repo_id,))
            cursor.execute("DELETE FROM files WHERE repo_id = ?", (repo_id,))

            # Insert repository entry
            cursor.execute(
                """
                INSERT OR REPLACE INTO repositories (id, url, name, local_path)
                VALUES (?, ?, ?, ?)
                """,
                (repo_id, repo_url, repo_name, local_path_str)
            )

            processed_rel_paths = set()

            for file_info in analyzed_files:
                raw_file = file_info["file"]
                full_file_path = file_info.get("full_path") or str(Path(raw_file).resolve())
                
                try:
                    rel_path = os.path.relpath(full_file_path, local_path_str)
                except ValueError:
                    rel_path = raw_file

                if rel_path in processed_rel_paths:
                    continue
                processed_rel_paths.add(rel_path)

                lang = "markdown" if full_file_path.lower().endswith(".md") else ("text" if full_file_path.lower().endswith(".txt") else "python")
                
                # Insert file
                cursor.execute(
                    """
                    INSERT INTO files (repo_id, relative_path, full_path, language, line_count)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (repo_id, rel_path, full_file_path, lang, file_info.get("line_count", 0))
                )
                file_id = cursor.lastrowid

                # Deduplicate and insert symbols
                seen_symbols = set()
                for sym in file_info.get("symbols", []):
                    sym_key = (sym["name"], sym["type"], sym.get("parent_class"), sym["start_line"])
                    if sym_key in seen_symbols:
                        continue
                    seen_symbols.add(sym_key)

                    cursor.execute(
                        """
                        INSERT INTO symbols (repo_id, file_id, name, symbol_type, parent_class, start_line, end_line, docstring, source_code)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            repo_id,
                            file_id,
                            sym["name"],
                            sym["type"],
                            sym.get("parent_class"),
                            sym["start_line"],
                            sym["end_line"],
                            sym.get("docstring", ""),
                            sym.get("source_code", "")
                        )
                    )

                # Deduplicate and insert imports
                seen_imports = set(file_info.get("imports", []))
                for imp in seen_imports:
                    cursor.execute(
                        """
                        INSERT INTO imports (repo_id, file_id, import_statement)
                        VALUES (?, ?, ?)
                        """,
                        (repo_id, file_id, imp)
                    )

                # Deduplicate and insert calls
                if "detailed_calls" in file_info:
                    seen_calls = set()
                    for call in file_info["detailed_calls"]:
                        caller = call["caller"]
                        callee = call["callee"]
                        call_key = (caller, callee)
                        if call_key in seen_calls:
                            continue
                        seen_calls.add(call_key)
                        cursor.execute(
                            """
                            INSERT INTO calls (repo_id, file_id, caller_symbol, callee_symbol)
                            VALUES (?, ?, ?, ?)
                            """,
                            (repo_id, file_id, caller, callee)
                        )
                else:
                    seen_calls = set(file_info.get("calls", []))
                    for call in seen_calls:
                        cursor.execute(
                            """
                            INSERT INTO calls (repo_id, file_id, caller_symbol, callee_symbol)
                            VALUES (?, ?, ?, ?)
                            """,
                            (repo_id, file_id, "file_scope", call)
                        )

            conn.commit()
        finally:
            conn.close()

    def get_symbol_definitions(self, repo_id: str, symbol_name: str) -> List[Dict[str, Any]]:
        """Returns definition records for a given symbol name."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT DISTINCT s.*, f.relative_path, f.full_path
                FROM symbols s
                JOIN files f ON s.file_id = f.id
                WHERE s.repo_id = ? AND s.name = ?
                """,
                (repo_id, symbol_name)
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def search_symbols_lexical(self, repo_id: str, query_token: str) -> List[Dict[str, Any]]:
        """Finds symbols matching a search token (partial or exact)."""
        pattern = f"%{query_token}%"
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT DISTINCT s.*, f.relative_path, f.full_path
                FROM symbols s
                JOIN files f ON s.file_id = f.id
                WHERE s.repo_id = ? AND (s.name LIKE ? OR f.relative_path LIKE ?)
                LIMIT 20
                """,
                (repo_id, pattern, pattern)
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_callers(self, repo_id: str, symbol_name: str) -> List[Dict[str, Any]]:
        """Finds calls and files where a symbol is referenced."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT DISTINCT c.*, f.relative_path
                FROM calls c
                JOIN files f ON c.file_id = f.id
                WHERE c.repo_id = ? AND c.callee_symbol = ?
                """,
                (repo_id, symbol_name)
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_repository_files(self, repo_id: str) -> List[Dict[str, Any]]:
        """Lists all indexed files for a repository (deduplicated)."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT DISTINCT * FROM files WHERE repo_id = ? ORDER BY relative_path",
                (repo_id,)
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_file_symbols(self, repo_id: str, relative_path: str) -> List[Dict[str, Any]]:
        """Retrieves symbols within a specific file."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT DISTINCT s.* FROM symbols s
                JOIN files f ON s.file_id = f.id
                WHERE s.repo_id = ? AND f.relative_path = ?
                ORDER BY s.start_line
                """,
                (repo_id, relative_path)
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()
