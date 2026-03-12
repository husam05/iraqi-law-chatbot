"""Hybrid retrieval system combining semantic and keyword search."""
import re
from dataclasses import dataclass
from typing import Optional
from collections import Counter
import math
from loguru import logger

from src.embeddings.embedder import Embedder
from src.retrieval.vector_store import VectorStore, InMemoryVectorStore
from src.ingestion.pdf_processor import normalize_arabic_text


@dataclass
class SearchResult:
    """A single search result with relevance information."""

    chunk_id: str
    text: str
    score: float
    document_name: str
    document_number: Optional[str]
    document_type: Optional[str]
    article_number: Optional[str]
    page_numbers: list[int]
    chunk_type: str
    # For hybrid search
    semantic_score: float = 0.0
    keyword_score: float = 0.0


class BM25:
    """Simple BM25 implementation for keyword search."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """Initialize BM25.

        Args:
            k1: Term frequency saturation parameter
            b: Document length normalization parameter
        """
        self.k1 = k1
        self.b = b
        self.documents: list[list[str]] = []
        self.doc_lengths: list[int] = []
        self.avg_doc_length: float = 0.0
        self.doc_freqs: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.doc_count: int = 0

    def fit(self, documents: list[str]) -> None:
        """Fit BM25 on a corpus of documents.

        Args:
            documents: List of document texts
        """
        self.documents = [self._tokenize(doc) for doc in documents]
        self.doc_lengths = [len(doc) for doc in self.documents]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0
        self.doc_count = len(self.documents)

        # Compute document frequencies
        self.doc_freqs = {}
        for doc in self.documents:
            unique_terms = set(doc)
            for term in unique_terms:
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1

        # Compute IDF
        self.idf = {}
        for term, df in self.doc_freqs.items():
            self.idf[term] = math.log(
                (self.doc_count - df + 0.5) / (df + 0.5) + 1
            )

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text into terms.

        Args:
            text: Input text

        Returns:
            List of tokens
        """
        # Normalize Arabic text
        text = normalize_arabic_text(text.lower())
        # Simple whitespace tokenization
        tokens = re.findall(r'\b\w+\b', text)
        return tokens

    def score(self, query: str, doc_idx: int) -> float:
        """Compute BM25 score for a document.

        Args:
            query: Query text
            doc_idx: Document index

        Returns:
            BM25 score
        """
        query_terms = self._tokenize(query)
        doc = self.documents[doc_idx]
        doc_length = self.doc_lengths[doc_idx]

        score = 0.0
        term_freqs = Counter(doc)

        for term in query_terms:
            if term not in self.idf:
                continue

            tf = term_freqs.get(term, 0)
            idf = self.idf[term]

            # BM25 formula
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (
                1 - self.b + self.b * doc_length / self.avg_doc_length
            )

            score += idf * numerator / denominator

        return score

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Search for documents matching query.

        Args:
            query: Query text
            top_k: Number of results to return

        Returns:
            List of (doc_idx, score) tuples
        """
        scores = []
        for idx in range(self.doc_count):
            score = self.score(query, idx)
            if score > 0:
                scores.append((idx, score))

        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class Retriever:
    """Hybrid retriever combining semantic and keyword search."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore | InMemoryVectorStore,
        use_hybrid: bool = True,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
    ):
        """Initialize the retriever.

        Args:
            embedder: Embedding generator
            vector_store: Vector store instance
            use_hybrid: Whether to use hybrid search (semantic + keyword)
            semantic_weight: Weight for semantic search scores
            keyword_weight: Weight for keyword search scores
        """
        self.embedder = embedder
        self.vector_store = vector_store
        self.use_hybrid = use_hybrid
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight

        # BM25 index (built lazily)
        self.bm25: Optional[BM25] = None
        self._documents: list[dict] = []

    def build_keyword_index(self, documents: list[dict]) -> None:
        """Build BM25 index for keyword search.

        Args:
            documents: List of document dictionaries with 'text' field
        """
        logger.info(f"Building BM25 index for {len(documents)} documents")
        self._documents = documents
        texts = [doc.get("text", "") for doc in documents]
        self.bm25 = BM25()
        self.bm25.fit(texts)
        logger.info("BM25 index built")

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[dict] = None,
        rerank: bool = True,
    ) -> list[SearchResult]:
        """Search for relevant documents.

        Args:
            query: Search query
            top_k: Number of results to return
            filters: Metadata filters
            rerank: Whether to rerank results

        Returns:
            List of SearchResult objects
        """
        logger.info(f"Searching for: {query[:50]}...")

        # Preprocess query
        processed_query = self._preprocess_query(query)

        # Semantic search
        query_embedding = self.embedder.embed_query(processed_query)
        semantic_results = self.vector_store.search(
            query_vector=query_embedding,
            top_k=top_k * 2 if self.use_hybrid else top_k,
            filters=filters,
        )

        # Keyword search (if hybrid and BM25 is built)
        keyword_results = []
        if self.use_hybrid and self.bm25 is not None:
            keyword_matches = self.bm25.search(processed_query, top_k=top_k * 2)
            keyword_results = [
                (self._documents[idx], score)
                for idx, score in keyword_matches
            ]

        # Combine results
        results = self._combine_results(
            semantic_results,
            keyword_results,
            top_k=top_k,
        )

        # Rerank if requested
        if rerank and len(results) > 1:
            results = self._rerank_results(results, query)

        return results[:top_k]

    def _preprocess_query(self, query: str) -> str:
        """Preprocess search query.

        Args:
            query: Raw query

        Returns:
            Preprocessed query
        """
        # Basic Arabic normalization
        query = normalize_arabic_text(query)

        # Remove common stop words (basic Arabic stop words)
        stop_words = {
            'في', 'من', 'إلى', 'على', 'عن', 'مع', 'هذا', 'هذه',
            'التي', 'الذي', 'التى', 'الذى', 'ما', 'هو', 'هي',
            'أن', 'إن', 'كان', 'كانت', 'يكون', 'تكون', 'و', 'أو',
        }

        words = query.split()
        filtered = [w for w in words if w not in stop_words]

        return ' '.join(filtered) if filtered else query

    def _combine_results(
        self,
        semantic_results: list[dict],
        keyword_results: list[tuple[dict, float]],
        top_k: int,
    ) -> list[SearchResult]:
        """Combine semantic and keyword search results.

        Args:
            semantic_results: Results from semantic search
            keyword_results: Results from keyword search
            top_k: Number of results to return

        Returns:
            Combined and scored results
        """
        # Create result map by chunk_id
        result_map: dict[str, dict] = {}

        # Add semantic results
        max_semantic = max((r["score"] for r in semantic_results), default=1.0)
        for result in semantic_results:
            chunk_id = result.get("chunk_id", str(result.get("id")))
            normalized_score = result["score"] / max_semantic if max_semantic > 0 else 0

            result_map[chunk_id] = {
                **result,
                "chunk_id": chunk_id,
                "semantic_score": normalized_score,
                "keyword_score": 0.0,
            }

        # Add keyword results
        if keyword_results:
            max_keyword = max((score for _, score in keyword_results), default=1.0)
            for doc, score in keyword_results:
                chunk_id = doc.get("chunk_id", str(doc.get("id")))
                normalized_score = score / max_keyword if max_keyword > 0 else 0

                if chunk_id in result_map:
                    result_map[chunk_id]["keyword_score"] = normalized_score
                else:
                    result_map[chunk_id] = {
                        **doc,
                        "chunk_id": chunk_id,
                        "semantic_score": 0.0,
                        "keyword_score": normalized_score,
                    }

        # Compute combined scores
        results = []
        for chunk_id, data in result_map.items():
            combined_score = (
                self.semantic_weight * data["semantic_score"] +
                self.keyword_weight * data["keyword_score"]
            )

            results.append(SearchResult(
                chunk_id=chunk_id,
                text=data.get("text", ""),
                score=combined_score,
                document_name=data.get("document_name", ""),
                document_number=data.get("document_number"),
                document_type=data.get("document_type"),
                article_number=data.get("article_number"),
                page_numbers=data.get("page_numbers", []),
                chunk_type=data.get("chunk_type", "text"),
                semantic_score=data["semantic_score"],
                keyword_score=data["keyword_score"],
            ))

        # Sort by combined score
        results.sort(key=lambda x: x.score, reverse=True)
        return results

    def _rerank_results(
        self,
        results: list[SearchResult],
        query: str,
    ) -> list[SearchResult]:
        """Rerank results based on additional signals.

        Args:
            results: Initial search results
            query: Original query

        Returns:
            Reranked results
        """
        # Simple reranking based on:
        # 1. Query terms appearing in text (boost)
        # 2. Article chunks (slight boost for legal queries)

        query_terms = set(normalize_arabic_text(query).split())

        for result in results:
            boost = 0.0
            text_lower = normalize_arabic_text(result.text)

            # Boost for query term matches
            text_terms = set(text_lower.split())
            overlap = len(query_terms & text_terms)
            boost += overlap * 0.05

            # Boost for article chunks (often most relevant)
            if result.chunk_type == "article":
                boost += 0.1

            # Apply boost
            result.score = min(1.0, result.score + boost)

        # Re-sort
        results.sort(key=lambda x: x.score, reverse=True)
        return results

    def get_document_count(self) -> int:
        """Get number of documents in the index.

        Returns:
            Document count
        """
        return self.vector_store.count()
