import os
import re
from pathlib import Path
from typing import List, Tuple


class SecurityError(Exception):
    """Raised when a security violation or path traversal is detected."""
    pass


# High-confidence regex patterns for secrets and API keys
SECRET_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("AWS Access Key", re.compile(r'(?:AKIA|ASIA)[0-9A-Z]{16}')),
    ("AWS Secret Key", re.compile(r'(?i)aws_secret_access_key\s*=\s*["\']?[A-Za-z0-9/+=]{40}["\']?')),
    ("Generic API Key", re.compile(r'(?i)(?:api_key|apikey|secret_key|auth_token)\s*=\s*["\']([A-Za-z0-9_.-]{16,})["\']')),
    ("GitHub Token", re.compile(r'ghp_[A-Za-z0-9]{36}')),
    ("RSA Private Key", re.compile(r'-----BEGIN (?:RSA )?PRIVATE KEY-----')),
    ("Bearer Token", re.compile(r'Bearer\s+[A-Za-z0-9\-._~+/]+=*'))
]


class SecurityScanner:
    """Security guard for secret redaction, path traversal protection, and prompt injection defense."""

    @staticmethod
    def redact_secrets(text: str) -> str:
        """Scans code text and redacts sensitive credentials, API keys, and private keys."""
        if not text:
            return ""
        sanitized_text = text
        for label, pattern in SECRET_PATTERNS:
            sanitized_text = pattern.sub(f"[REDACTED_{label.upper().replace(' ', '_')}]", sanitized_text)
        return sanitized_text

    @staticmethod
    def validate_safe_path(target_path: str | Path, base_dir: str | Path) -> Path:
        """Validates that target_path is within base_dir to prevent directory traversal attacks."""
        resolved_base = Path(base_dir).expanduser().resolve()
        resolved_target = Path(target_path).expanduser().resolve()

        if not str(resolved_target).startswith(str(resolved_base)):
            raise SecurityError(f"Access denied: Path '{target_path}' escapes workspace boundary '{base_dir}'")
        return resolved_target

    @staticmethod
    def sanitize_untrusted_content(content: str) -> str:
        """Redacts secrets and wraps repository data safely to defend against prompt injection."""
        redacted = SecurityScanner.redact_secrets(content)
        # Neutralize markdown/XML system prompt escape markers
        neutralized = redacted.replace("<|im_start|>", "").replace("<|im_end|>", "")
        return f"<untrusted_code_content>\n{neutralized}\n</untrusted_code_content>"
