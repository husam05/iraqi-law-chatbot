"""Embedding generator using multilingual models optimized for Arabic."""
import re
from dataclasses import dataclass
from typing import Optional
import numpy as np
from loguru import logger

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    logger.warning("sentence-transformers not installed")

from src.ingestion.chunker import DocumentChunk


@dataclass
class EmbeddingResult:
    """Container for embedding with metadata."""

    chunk_id: str
    embedding: np.ndarray
    text: str
    metadata: dict


class Embedder:
    """Embedding generator for Arabic legal documents.

    Uses multilingual-e5-large by default, which has excellent Arabic support.
    """

    # Default model with strong Arabic support
    DEFAULT_MODEL = "intfloat/multilingual-e5-large"

    # E5 models require specific prefixes
    E5_QUERY_PREFIX = "query: "
    E5_PASSAGE_PREFIX = "passage: "

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
    ):
        """Initialize the embedding generator.

        Args:
            model_name: Name of the sentence-transformer model to use
            device: Device to run model on ('cuda', 'cpu', or None for auto)
            normalize_embeddings: Whether to L2-normalize embeddings
        """
        if not HAS_SENTENCE_TRANSFORMERS:
            raise ImportError(
                "sentence-transformers is required. "
                "Install with: pip install sentence-transformers"
            )

        self.model_name = model_name or self.DEFAULT_MODEL
        self.normalize_embeddings = normalize_embeddings

        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name, device=device)
        self.embedding_dimension = self.model.get_sentence_embedding_dimension()

        # Check if this is an E5 model (requires prefixes)
        self.is_e5_model = "e5" in self.model_name.lower()

        logger.info(
            f"Model loaded. Dimension: {self.embedding_dimension}, "
            f"Device: {self.model.device}"
        )

    def embed_text(self, text: str, is_query: bool = False) -> np.ndarray:
        """Generate embedding for a single text.

        Args:
            text: Text to embed
            is_query: Whether this is a query (vs passage/document)

        Returns:
            Embedding vector as numpy array
        """
        # Preprocess text
        processed_text = self._preprocess_text(text)

        # Add E5 prefix if needed
        if self.is_e5_model:
            prefix = self.E5_QUERY_PREFIX if is_query else self.E5_PASSAGE_PREFIX
            processed_text = prefix + processed_text

        embedding = self.model.encode(
            processed_text,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )

        return embedding

    def embed_texts(
        self,
        texts: list[str],
        is_query: bool = False,
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed
            is_query: Whether these are queries (vs passages/documents)
            batch_size: Batch size for encoding
            show_progress: Whether to show progress bar

        Returns:
            Array of embedding vectors
        """
        # Preprocess all texts
        processed_texts = [self._preprocess_text(t) for t in texts]

        # Add E5 prefixes if needed
        if self.is_e5_model:
            prefix = self.E5_QUERY_PREFIX if is_query else self.E5_PASSAGE_PREFIX
            processed_texts = [prefix + t for t in processed_texts]

        embeddings = self.model.encode(
            processed_texts,
            normalize_embeddings=self.normalize_embeddings,
            batch_size=batch_size,
            show_progress_bar=show_progress,
        )

        return embeddings

    def embed_chunks(
        self,
        chunks: list[DocumentChunk],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> list[EmbeddingResult]:
        """Generate embeddings for document chunks.

        Args:
            chunks: List of DocumentChunk objects
            batch_size: Batch size for encoding
            show_progress: Whether to show progress bar

        Returns:
            List of EmbeddingResult objects
        """
        logger.info(f"Generating embeddings for {len(chunks)} chunks")

        # Use normalized content for embedding
        texts = [chunk.normalized_content or chunk.content for chunk in chunks]

        embeddings = self.embed_texts(
            texts,
            is_query=False,
            batch_size=batch_size,
            show_progress=show_progress,
        )

        results = []
        for chunk, embedding in zip(chunks, embeddings):
            metadata = {
                "document_id": chunk.document_id,
                "document_name": chunk.document_name,
                "document_type": chunk.document_type,
                "document_number": chunk.document_number,
                "chunk_index": chunk.chunk_index,
                "chunk_type": chunk.chunk_type,
                "article_number": chunk.article_number,
                "section_title": chunk.section_title,
                "clause_numbers": chunk.clause_numbers,
                "page_numbers": chunk.page_numbers,
            }

            results.append(EmbeddingResult(
                chunk_id=chunk.id,
                embedding=embedding,
                text=chunk.content,
                metadata=metadata,
            ))

        logger.info(f"Generated {len(results)} embeddings")
        return results

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a search query.

        Args:
            query: Search query text

        Returns:
            Query embedding vector
        """
        return self.embed_text(query, is_query=True)

    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for embedding.

        Args:
            text: Raw text

        Returns:
            Preprocessed text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)

        # Truncate if too long (most models have 512 token limit)
        # Rough estimate: 1 Arabic word ≈ 2-3 tokens
        max_chars = 1500
        if len(text) > max_chars:
            text = text[:max_chars]

        return text.strip()

    def compute_similarity(
        self,
        query_embedding: np.ndarray,
        document_embeddings: np.ndarray,
    ) -> np.ndarray:
        """Compute cosine similarity between query and documents.

        Args:
            query_embedding: Query embedding vector
            document_embeddings: Array of document embeddings

        Returns:
            Array of similarity scores
        """
        # If embeddings are normalized, dot product = cosine similarity
        if self.normalize_embeddings:
            return np.dot(document_embeddings, query_embedding)

        # Otherwise compute cosine similarity
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        doc_norms = document_embeddings / np.linalg.norm(
            document_embeddings, axis=1, keepdims=True
        )
        return np.dot(doc_norms, query_norm)


class CachedEmbedder(Embedder):
    """Embedder with caching support for repeated queries."""

    def __init__(self, *args, cache_size: int = 1000, **kwargs):
        """Initialize cached embedder.

        Args:
            cache_size: Maximum number of embeddings to cache
            *args, **kwargs: Passed to Embedder.__init__
        """
        super().__init__(*args, **kwargs)

        from functools import lru_cache
        self._embed_cached = lru_cache(maxsize=cache_size)(self._embed_single)

    def _embed_single(self, text: str, is_query: bool) -> tuple:
        """Embed single text (cached version returns tuple for hashability)."""
        embedding = super().embed_text(text, is_query)
        return tuple(embedding.tolist())

    def embed_text(self, text: str, is_query: bool = False) -> np.ndarray:
        """Generate embedding with caching.

        Args:
            text: Text to embed
            is_query: Whether this is a query

        Returns:
            Embedding vector
        """
        cached_result = self._embed_cached(text, is_query)
        return np.array(cached_result)
