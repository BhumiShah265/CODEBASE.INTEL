from typing import Any, Dict, List


class CodeChunker:
    """Code-aware structural chunker that respects AST symbol boundaries and retains code metadata."""

    def __init__(self, max_lines_per_chunk: int = 80):
        self.max_lines_per_chunk = max_lines_per_chunk

    def chunk_analyzed_file(self, file_analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Creates structural code chunks from AST-analyzed file output."""
        chunks = []
        file_path = file_analysis["file"]
        symbols = file_analysis.get("symbols", [])
        imports = file_analysis.get("imports", [])
        source_code = file_analysis.get("source_code", "")

        if not symbols:
            # Fallback for empty files or files without top-level symbols (e.g. __init__.py)
            source_lines = source_code.splitlines()

            if source_lines:
                chunks.append({
                    "chunk_id": f"{file_path}:module:1-{len(source_lines)}",
                    "file_path": file_path,
                    "symbol_name": "module",
                    "symbol_type": "module",
                    "parent_class": None,
                    "start_line": 1,
                    "end_line": len(source_lines),
                    "imports": imports,
                    "source_code": source_code
                })
            return chunks

        # Chunk each extracted symbol
        for sym in symbols:
            code_text = sym.get("source_code", "")
            lines = code_text.splitlines()
            start = sym["start_line"]
            end = sym["end_line"]

            if len(lines) <= self.max_lines_per_chunk:
                chunks.append({
                    "chunk_id": f"{file_path}:{sym['name']}:{start}-{end}",
                    "file_path": file_path,
                    "symbol_name": sym["name"],
                    "symbol_type": sym["type"],
                    "parent_class": sym.get("parent_class"),
                    "start_line": start,
                    "end_line": end,
                    "imports": imports,
                    "source_code": code_text
                })
            else:
                # Intelligently split large functions/classes into sub-chunks
                chunk_header = f"# Symbol: {sym['name']} ({sym['type']}) | File: {file_path}\n"
                step = self.max_lines_per_chunk - 5
                for idx in range(0, len(lines), step):
                    sub_lines = lines[idx: idx + self.max_lines_per_chunk]
                    sub_start = start + idx
                    sub_end = min(start + idx + len(sub_lines) - 1, end)
                    sub_code = chunk_header + "\n".join(sub_lines)

                    chunks.append({
                        "chunk_id": f"{file_path}:{sym['name']}:{sub_start}-{sub_end}",
                        "file_path": file_path,
                        "symbol_name": sym["name"],
                        "symbol_type": sym["type"],
                        "parent_class": sym.get("parent_class"),
                        "start_line": sub_start,
                        "end_line": sub_end,
                        "imports": imports,
                        "source_code": sub_code
                    })

        return chunks
