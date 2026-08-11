import math
import re
from typing import Any, Dict, List, Tuple
import numpy as np


class VectorStore:
    """Lightweight vector store for semantic code chunk retrieval based on term vector embeddings and cosine similarity."""

    def __init__(self):
        self.chunks: List[Dict[str, Any]] = []
        self.vocabulary: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([])
        self.doc_vectors: np.ndarray = np.array([])

    @staticmethod
    def tokenize_code(text: str) -> List[str]:
        """Tokenizes code text, splitting camelCase, snake_case, and code identifiers into terms."""
        if not text:
            return []
        # Split on non-alphanumeric characters
        raw_tokens = re.findall(r'[A-Za-z0-9_]+', text)
        tokens = []
        for token in raw_tokens:
            # Sub-tokenise camelCase and snake_case
            sub_tokens = re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\b)|[0-9]+', token)
            if sub_tokens:
                tokens.extend([st.lower() for st in sub_tokens])
            else:
                tokens.append(token.lower())
        return tokens

    def add_chunks(self, chunks: List[Dict[str, Any]]):
        """Indexes structural chunks and computes TF-IDF term vector representations."""
        self.chunks = chunks
        if not chunks:
            return

        # 1. Build vocabulary
        doc_tokens_list = []
        vocab_set = set()

        for chunk in chunks:
            text = f"{chunk.get('symbol_name', '')} {chunk.get('symbol_type', '')} {chunk.get('source_code', '')}"
            tokens = self.tokenize_code(text)
            doc_tokens_list.append(tokens)
            vocab_set.update(tokens)

        vocab_list = sorted(list(vocab_set))
        self.vocabulary = {term: idx for idx, term in enumerate(vocab_list)}
        num_docs = len(chunks)
        vocab_size = len(vocab_list)

        if vocab_size == 0:
            return

        # 2. Compute Term Frequency (TF) matrix
        tf_matrix = np.zeros((num_docs, vocab_size), dtype=np.float32)
        doc_freq = np.zeros(vocab_size, dtype=np.float32)

        for doc_idx, tokens in enumerate(doc_tokens_list):
            if not tokens:
                continue
            token_counts = {}
            for token in tokens:
                if token in self.vocabulary:
                    token_counts[token] = token_counts.get(token, 0) + 1

            for token, count in token_counts.items():
                term_idx = self.vocabulary[token]
                tf_matrix[doc_idx, term_idx] = count / len(tokens)

            for term_idx in set([self.vocabulary[t] for t in tokens if t in self.vocabulary]):
                doc_freq[term_idx] += 1

        # 3. Compute Inverse Document Frequency (IDF)
        self.idf = np.log((num_docs + 1) / (doc_freq + 1)) + 1.0

        # 4. Compute TF-IDF Vectors and normalize
        self.doc_vectors = tf_matrix * self.idf
        norms = np.linalg.norm(self.doc_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.doc_vectors = self.doc_vectors / norms

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Performs semantic similarity search against indexed code chunks."""
        if not self.chunks or self.doc_vectors.size == 0:
            return []

        query_tokens = self.tokenize_code(query)
        if not query_tokens:
            return []

        vocab_size = len(self.vocabulary)
        query_tf = np.zeros(vocab_size, dtype=np.float32)
        token_counts = {}

        from difflib import get_close_matches
        for token in query_tokens:
            if token in self.vocabulary:
                token_counts[token] = token_counts.get(token, 0) + 1
                
            # Semantic expansion ALWAYS (e.g. orchestration -> orchestrator)
            matches = get_close_matches(token, self.vocabulary.keys(), n=3, cutoff=0.65)
            for match in matches:
                if match != token:
                    token_counts[match] = token_counts.get(match, 0) + 0.8

        for token, count in token_counts.items():
            if token in self.vocabulary:
                term_idx = self.vocabulary[token]
                query_tf[term_idx] = count / len(query_tokens)

        query_vector = query_tf * self.idf
        query_norm = np.linalg.norm(query_vector)
        if query_norm > 0:
            query_vector = query_vector / query_norm

        # Cosine similarity scores
        scores = np.dot(self.doc_vectors, query_vector)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0.0:
                results.append({
                    "score": round(score, 4),
                    "chunk": self.chunks[idx]
                })

        return results
