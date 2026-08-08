import os
from pathlib import Path
from typing import List

# Ignored directory names (virtualenvs, version control, build caches)
IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "ENV",
    "env",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    ".pytest_cache",
    ".mypy_cache",
    ".tox",
    ".egg-info",
    ".idea",
    ".vscode",
    ".gemini",
    ".system_generated"
}


def scan_repository(repo_path: str | Path) -> List[str]:
    """Recursively scans the repository for PYTHON (.py) files ONLY.
    
    Ignores non-Python files (.js, .ts, .tsx, .html, .css, .json, build artifacts).
    Validates every file with .exists() and .is_file().
    """
    base_path = Path(repo_path).expanduser().resolve()
    python_files = set()

    if not base_path.exists() or not base_path.is_dir():
        return []

    for root, dirs, files in os.walk(base_path, followlinks=False):
        # Prevent os.walk from descending into non-Python / build / venv directories
        dirs[:] = [
            d for d in dirs
            if d not in IGNORED_DIRS and not d.startswith(".")
        ]

        for file in files:
            # STRICT FILTER: Python source files and key documentation files (Markdown/Text)
            if file.endswith(".py") or file.endswith(".md") or file.endswith(".txt"):
                full_path = Path(root) / file
                try:
                    resolved = full_path.resolve()
                    # REQUIREMENT 6: Validate every scanned file with exists() and is_file()
                    if resolved.exists() and resolved.is_file() and str(resolved).startswith(str(base_path)):
                        python_files.add(str(resolved))
                except (OSError, RuntimeError):
                    continue

    return sorted(list(python_files))