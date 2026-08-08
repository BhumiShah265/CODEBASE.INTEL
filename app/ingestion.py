import re
import shutil
import subprocess
from pathlib import Path
from typing import Union


class IngestionError(Exception):
    """Base exception for repository ingestion errors."""
    pass


class InvalidURLError(IngestionError, ValueError):
    """Raised when the provided repository URL is invalid."""
    pass


class DestinationExistsError(IngestionError, FileExistsError):
    """Raised when the target destination directory already exists."""
    pass


class GitNotInstalledError(IngestionError, RuntimeError):
    """Raised when Git is not installed or not found in system PATH."""
    pass


class CloneFailedError(IngestionError, RuntimeError):
    """Raised when the `git clone` process fails."""
    pass


# GitHub URL regex supporting HTTPS and SSH formats
GITHUB_URL_REGEX = re.compile(
    r"^(https?://(?:www\.)?github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?/?|git@github\.com:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?)$"
)


def is_valid_github_url(url: str) -> bool:
    """Validate whether the given URL is a valid GitHub repository URL."""
    if not isinstance(url, str) or not url.strip():
        return False
    return bool(GITHUB_URL_REGEX.match(url.strip()))


def clone_repository(repo_url: str, destination: Union[str, Path]) -> Path:
    """Clones a GitHub repository into an isolated workspace directory."""
    if not repo_url or not is_valid_github_url(repo_url):
        raise InvalidURLError("Repository URL cannot be empty or invalid")

    if shutil.which("git") is None:
        raise GitNotInstalledError("Git is not installed or available in system PATH")

    dest_path = Path(destination).expanduser().resolve()

    if dest_path.exists() and any(dest_path.iterdir()):
        raise DestinationExistsError(f"Destination already exists and is non-empty: {dest_path}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        ["git", "clone", repo_url.strip(), str(dest_path)],
        capture_output=True,
        text=True,
        check=False
    )

    if result.returncode != 0:
        if dest_path.exists():
            shutil.rmtree(dest_path, ignore_errors=True)
        error_msg = result.stderr.strip() or result.stdout.strip() or "Unknown clone failure"
        raise CloneFailedError(f"Failed to clone repository: {error_msg}")

    return dest_path