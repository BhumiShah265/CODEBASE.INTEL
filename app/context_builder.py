from typing import Any, Dict, List
from app.security import SecurityScanner


class ContextBuilder:
    """Formats retrieved code items into grounded context windows with source citations."""

    def __init__(self, max_context_chars: int = 12000):
        self.max_context_chars = max_context_chars

    def build_context(self, retrieved_items: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Constructs formatted prompt context text and citation manifest."""
        formatted_blocks = []
        citations = []
        current_chars = 0

        for item in retrieved_items:
            citation_str = f"{item['file_path']}:{item['start_line']}-{item['end_line']}"
            block = (
                f"--- SOURCE: {citation_str} | Symbol: {item['symbol_name']} ({item['symbol_type']}) ---\n"
                f"{item['source_code']}\n"
            )

            if current_chars + len(block) > self.max_context_chars:
                break

            formatted_blocks.append(block)
            citations.append({
                "citation": citation_str,
                "file_path": item["file_path"],
                "symbol_name": item["symbol_name"],
                "symbol_type": item["symbol_type"],
                "start_line": item["start_line"],
                "end_line": item["end_line"]
            })
            current_chars += len(block)

        context_str = SecurityScanner.sanitize_untrusted_content("\n".join(formatted_blocks))

        return {
            "context_text": context_str,
            "citations": citations,
            "chunks": retrieved_items,
            "char_count": current_chars
        }
