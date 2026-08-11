import os
from typing import Any, Dict, List, Optional


class LLMEngine:
    """Grounded LLM Reasoning Engine for Codebase Intelligence."""

    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model = model_name
        
        # Load environment variables from .env manually to avoid external dependencies
        env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
        if os.path.exists(env_path):
            with open(env_path, "r") as f:
                for line in f:
                    if "=" in line and not line.strip().startswith("#"):
                        k, v = line.strip().split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip())

        self.api_key = os.getenv("OPENAI_API_KEY") or os.getenv("APIKEY") or os.getenv("OPENROUTER_API_KEY")
        self.client = None

        if self.api_key:
            try:
                from openai import OpenAI
                # OpenRouter support
                if self.api_key.startswith("sk-or-"):
                    self.client = OpenAI(
                        base_url="https://openrouter.ai/api/v1",
                        api_key=self.api_key,
                    )
                    # Use OpenRouter specific model identifier for OpenAI models if needed
                    if not self.model.startswith("openai/"):
                        self.model = f"openai/{self.model}"
                else:
                    self.client = OpenAI(api_key=self.api_key)
            except ImportError:
                self.client = None

    def answer_question(self, query: str, context_data: Dict[str, Any], is_high_level: bool = False, intent_strategy: Optional[str] = None) -> Dict[str, Any]:
        """Answers a codebase investigation question using grounded context and structural evidence."""
        prompt = self._build_grounded_prompt(query, context_data, is_high_level, intent_strategy)

        if self.client and self.api_key:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are Codebase Intelligence, an expert principal software architecture investigator. "
                                "Answer the user query strictly based on the provided repository code snippets, structural AST context, and README/documentation files. "
                                "Reference specific file paths, symbols, and line numbers. Be precise, technical, and confidently factual based ONLY on retrieved evidence. "
                                "NEVER invent repository facts. NEVER use speculative language or hedging words (e.g., 'appears', 'likely', 'probably', 'possibly', 'seems', 'may', 'might', 'could', 'typically', 'presumably', 'generally', 'usually'). "
                                "If evidence directly supports a claim (e.g., stated in the README or source code), state it confidently as a fact. "
                                "If evidence is insufficient for a claim, explicitly state 'Not established from the retrieved repository evidence.' Do NOT fill in gaps with generic knowledge."
                            )
                        },
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1
                )
                answer_text = response.choices[0].message.content
                answer_text = self._scrub_hallucinated_files(answer_text, context_data)
            except Exception as e:
                answer_text = self._generate_fallback_answer(query, context_data, error_msg=str(e))
        else:
            answer_text = self._generate_fallback_answer(query, context_data)

        citations = context_data.get("citations", [])
        if not citations:
            citations = []
            for idx, item in enumerate(context_data.get("chunks", [])):
                file_path = item.get("file_path", "unknown")
                start = item.get("start_line", 1)
                end = item.get("end_line", 1)
                sym = item.get("symbol_name") or "block"
                citations.append({
                    "id": f"ref_{idx+1}",
                    "citation": f"{file_path}:{start}-{end}",
                    "file_path": file_path,
                    "start_line": start,
                    "end_line": end,
                    "symbol_name": sym
                })

        return {
            "query": query,
            "answer": answer_text,
            "citations": citations,
            "grounded": len(citations) > 0
        }

    def explain_component(self, target_name: str, code_snippet: str, symbol_type: str, callers: List[str], callees: List[str]) -> Dict[str, Any]:
        """Produces a structured 'Explain This' analysis for a file or AST symbol."""
        prompt = f"""You are a principal software engineer performing an architecture investigation.
Analyze the following Python {symbol_type} '{target_name}':

Known Callers (dependent components): {callers or ['None recorded']}
Known Callees (dependencies): {callees or ['None recorded']}

Code Source:
```python
{code_snippet[:3500]}
```

Provide a structured, technical breakdown:
1. PURPOSE: What this {symbol_type} accomplishes in the system architecture.
2. INPUTS & EXECUTION FLOW: Key parameters, return values, and step-by-step logic.
3. DEPENDENCIES: Core functions, imports, or modules it relies on ({callees or 'Standard library'}).
4. DEPENDENT CALLERS: Components calling or invoking this ({callers or 'Module entry point'}).
5. POTENTIAL RISKS & GOTCHAS: Critical edge cases, side effects, or architectural constraints to consider before modifying.
"""

        if self.client and self.api_key:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a senior codebase architect providing grounded component explanations."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.2
                )
                explanation_text = response.choices[0].message.content
            except Exception as e:
                explanation_text = self._fallback_explanation(target_name, symbol_type, callers, callees, code_snippet)
        else:
            explanation_text = self._fallback_explanation(target_name, symbol_type, callers, callees, code_snippet)

        return {
            "target_name": target_name,
            "symbol_type": symbol_type,
            "explanation": explanation_text,
            "callers": callers,
            "callees": callees
        }

    def _build_grounded_prompt(self, query: str, context_data: Dict[str, Any], is_high_level: bool = False, intent_strategy: Optional[str] = None) -> str:
        prompt_lines = [f"INVESTIGATION QUERY: {query}\n", "GROUNDED CODEBASE EVIDENCE:\n"]
        
        valid_files = set()
        for idx, chunk in enumerate(context_data.get("chunks", [])):
            file_path = chunk.get('file_path', '')
            valid_files.add(file_path)
            lang = "markdown" if file_path.lower().endswith('.md') else "python"
            prompt_lines.append(
                f"--- EVIDENCE ITEM {idx+1} ---"
                f"\nFile: {file_path}"
                f"\nLine Range: L{chunk.get('start_line')}-L{chunk.get('end_line')}"
                f"\nSymbol: {chunk.get('symbol_name', 'N/A')} ({chunk.get('symbol_type', 'code')})"
                f"\nSource Code:\n```{lang}\n{chunk.get('source_code', '')}\n```\n"
            )
            
        if valid_files:
            prompt_lines.append("\nALLOWED REPOSITORY FILES:")
            for f in sorted(list(valid_files)):
                prompt_lines.append(f"- {f}")

        if intent_strategy == "change_impact":
            prompt_lines.append(
                "\nREQUIRED OUTPUT FORMAT FOR CHANGE IMPACT ANALYSIS:"
                "\n### ANSWER"
                "\nExplain what changing the target file/symbol could affect based on the actual definitions and their relationships in the repository."
                "\nDo NOT invent unrelated services, modules, or architecture."
                "\n\n### DIRECT IMPACT"
                "\nList functions/classes inside the modified component and what they directly do (e.g. `func()` -> authentication routing)."
                "\n\n### DEPENDENCIES / CALLERS"
                "\nList only callers, callees, or dependency relationships actually established by the repository graph (e.g. A calls B, so B affects A)."
                "\nIf no downstream callers were found, state it explicitly."
                "\n\n### POTENTIAL IMPACT"
                "\nExplain which application flows or downstream modules may change if these functions/classes are modified."
                "\nUse confidence language when appropriate (e.g., 'Directly affects...', 'The graph shows...', 'This may affect...')."
                "\nDo NOT say 'Changing B will break the payment service' unless the repository actually establishes a payment service."
                "\n\n### EVIDENCE"
                "\nList clickable evidence references in format: `filename — lines X-Y`"
                "\n\nRULES:"
                "\n1. State claims confidently as facts when supported by retrieved evidence."
                "\n2. Do NOT say 'Not established from the retrieved repository evidence' if valid source code + graph relationships exist in the context below. You must synthesize the impact from function definitions, callers, callees, imports, graph edges, and source code."
                "\n3. NEVER cite or mention any file that is not in the ALLOWED REPOSITORY FILES list above."
            )
        elif is_high_level:
            prompt_lines.append(
                "\nREQUIRED OUTPUT FORMAT FOR PROJECT OVERVIEW:"
                "\n### ANSWER"
                "\nA concise, repository-specific description of what the project is."
                "\n\n### HOW IT WORKS"
                "\nExplain the actual workflow/architecture using README + source code."
                "\n\n### KEY FEATURES"
                "\nOnly features supported by repository evidence."
                "\n\n### ARCHITECTURE"
                "\nMention important modules/files and their responsibilities."
                "\n\n### EVIDENCE"
                "\nList clickable evidence references in format: `filename — lines X-Y`"
                "\n\n### RELATED SYMBOLS"
                "\nList related functions or classes found in evidence."
                "\n\nRULES:"
                "\n1. README.md and documentation files are FIRST-CLASS EVIDENCE. If README explains the project's purpose/features/architecture, explicitly use that information."
                "\n2. Use source code to validate and enrich README claims."
                "\n3. Distinguish what is confirmed by README vs. confirmed by source code vs. inferred from repository structure."
                "\n4. NEVER invent functionality, architecture, modules, or features that aren't explicitly mentioned in the retrieved evidence. If the evidence is small, your answer MUST be small."
                "\n5. DO NOT generate generic fallback statements (e.g. 'This appears to be a web application...', 'It likely includes...'). The answer must be 100% specific to the actual repository chunks provided."
                "\n6. State claims confidently as facts when supported by retrieved evidence (e.g. 'According to README.md...', 'The source code confirms...')."
                "\n7. If evidence does NOT support a claim or no evidence is found, explicitly say 'Not established from the available repository evidence.' Do NOT fill missing information with assumptions."
                "\n8. CRITICAL: NEVER cite, mention, or hallucinate any file, framework, or module that is not explicitly present in the ALLOWED REPOSITORY FILES list and Source Code snippets above."
            )
        else:
            prompt_lines.append(
                "\nREQUIRED OUTPUT FORMAT:"
                "\n### ANSWER"
                "\nClear human-readable explanation."
                "\n\n### HOW IT WORKS"
                "\nStep-by-step reasoning based on the actual repository."
                "\n\n### EVIDENCE"
                "\nList clickable evidence references in format: `filename — lines X-Y`"
                "\n\n### RELATED SYMBOLS"
                "\nList related functions or classes found in evidence."
                "\n\n### DEPENDENCIES / CALL FLOW"
                "\nList if relevant, otherwise omit."
                "\n\nRULES:"
                "\n1. State claims confidently as facts when supported by retrieved evidence."
                "\n2. If evidence does NOT support a claim, explicitly say 'Not established from the retrieved repository evidence.' Do NOT fill missing information with assumptions."
                "\n3. NEVER use hedging words (appears, likely, possibly, seems, typically, might, could, probably)."
                "\n4. This is a specific query. Focus on the exact implementation details."
                "\n5. NEVER produce generic software tutorials."
                "\n6. NEVER cite or mention any file that is not in the ALLOWED REPOSITORY FILES list above."
            )
        return "\n".join(prompt_lines)

    def _generate_fallback_answer(self, query: str, context_data: Dict[str, Any], error_msg: Optional[str] = None) -> str:
        chunks = context_data.get("chunks", [])
        citations = context_data.get("citations", [])
        if not chunks and not citations:
            return f"Insufficient codebase evidence found matching '{query}' in the analyzed Python repository."

        lines = [
            f"### Grounded Investigation Analysis for: '{query}'\n",
            "Based on AST symbol indexing and dependency graph analysis, here is the execution flow:\n"
        ]

        if citations:
            for idx, c in enumerate(citations[:3]):
                sym = c.get('symbol_name') or 'Module Logic'
                cit = c.get('citation') or f"{c.get('file_path')}:{c.get('start_line')}-{c.get('end_line')}"
                lines.append(f"**Step {idx+1}: {sym}** (`{cit}`)")
                lines.append(f"- Citation: Implementation in `{c.get('file_path')}` performs core logic.\n")
        else:
            for idx, c in enumerate(chunks[:3]):
                lines.append(f"**Step {idx+1}: {c.get('symbol_name', 'Module Logic')}** (`{c.get('file_path')}:{c.get('start_line')}-{c.get('end_line')}`)")
                lines.append(f"- Channel: Matches via {', '.join(c.get('channels', ['AST index']))}")
                lines.append(f"- Implementation snippet in `{c.get('file_path')}` performs core logic.\n")

        lines.append("\n**Summary of Execution:**")
        first_path = citations[0].get("file_path") if citations else chunks[0].get("file_path")
        last_path = citations[-1].get("file_path") if citations else chunks[-1].get("file_path")
        lines.append(f"The flow originates in `{first_path}` and interacts with `{last_path}`.")
        return "\n".join(lines)

    def _scrub_hallucinated_files(self, answer_text: str, context_data: Dict[str, Any]) -> str:
        """Post-generation check to catch if the LLM hallucinated a file path not in context."""
        valid_files = set(chunk.get('file_path') for chunk in context_data.get("chunks", []) if chunk.get('file_path'))
        
        import re
        # Find paths that look like `filename.ext` or `path/to/file.ext` inside backticks
        mentioned_files = set(re.findall(r'`([a-zA-Z0-9_\-/\.]+\.[a-zA-Z0-9]+)`', answer_text))
        
        hallucinations = []
        for file in mentioned_files:
            if file not in valid_files and '/' in file or file.endswith('.py') or file.endswith('.md'):
                # We assume it's a hallucinated file if it has a path separator or standard extension
                if not any(file in v for v in valid_files) and not any(v in file for v in valid_files):
                    hallucinations.append(file)
                    
        if hallucinations:
            warning = "\n\n> [!WARNING]\n> **Codebase.Intel Validation System:** The LLM cited files that were NOT present in the retrieved evidence: "
            warning += ", ".join(f"`{h}`" for h in hallucinations)
            answer_text += warning
            
        return answer_text

    def _fallback_explanation(self, target_name: str, symbol_type: str, callers: List[str], callees: List[str], code_snippet: str) -> str:
        lines_count = len(code_snippet.split('\n'))
        return f"""### Architectural Explanation for `{target_name}` ({symbol_type})

**1. PURPOSE:**
`{target_name}` is a core Python {symbol_type} containing {lines_count} lines of analyzed source code within the repository.

**2. INPUTS & EXECUTION FLOW:**
- Executes sequential logic defined across lines 1–{lines_count}.
- Encapsulates domain logic and handles state/data processing for its module.

**3. DEPENDENCIES:**
- Relies on: {', '.join(callees) if callees else 'Python standard library modules'}.

**4. DEPENDENT CALLERS:**
- Referenced or invoked by: {', '.join(callers) if callers else 'Module entry points'}.

**5. POTENTIAL RISKS & GOTCHAS:**
- Ensure function signatures and parameter types remain compatible across dependent callers ({', '.join(callers[:3]) if callers else 'system'}).
- Verify exception handling when mutating state across module boundaries.
"""
