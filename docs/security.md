# Security Model & Untrusted Code Protection

Codebase Intelligence treats every user-submitted repository as **UNTRUSTED INPUT**.

## Security Directives

### 1. Static Execution Policy
- **ZERO CODE EXECUTION**: The platform **NEVER** executes repository code during scanning, parsing, indexing, or retrieval.
- No `setup.py`, `npm install`, `exec()`, or arbitrary shell execution occurs from repository content.

### 2. Secret Redaction (`app/security.py`)
- Automatically redacts API keys, AWS credentials, SSH private keys, and passwords before logging, vector storage, or LLM context construction.
- Patterns covered:
  - AWS Access Key IDs & Secret Access Keys
  - GitHub Personal Access Tokens (`ghp_...`)
  - Generic API keys (`api_key = "..."`)
  - RSA/EC Private Key blocks

### 3. Path Traversal & Workspace Isolation
- Isolated directory sandboxing under `/tmp/codebase_intel/`.
- Strict path canonicalization (`Path.resolve()`) validating that target files never escape the workspace directory boundaries.

### 4. Prompt Injection Neutralization
- Wraps untrusted repository source code inside `<untrusted_code_content>` delimiters.
- Strips special LLM system control tokens (`<|im_start|>`, `<|im_end|>`).
