"""Tests for retrieval system."""
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.retriever import Retriever, SearchResult, BM25
from src.retrieval.vector_store import InMemoryVectorStore
from src.embeddings.embedder import EmbeddingResult


class TestBM25:
    """Tests for BM25 keyword search."""

    def test_fit_documents(self):
        """Test fitting BM25 on documents."""
        bm25 = BM25()
        documents = [
            "قانون العقوبات العراقي",
            "قانون الأحوال الشخصية",
            "قانون العمل",
        ]
        bm25.fit(documents)

        assert bm25.doc_count == 3
        assert len(bm25.documents) == 3
        assert "قانون" in bm25.doc_freqs

    def test_search_returns_results(self):
        """Test BM25 search returns ranked results."""
        bm25 = BM25()
        documents = [
            "قانون العقوبات العراقي",
            "قانون الأحوال الشخصية",
            "دستور جمهورية العراق",
        ]
        bm25.fit(documents)

        results = bm25.search("قانون", top_k=2)

        assert len(results) == 2
        # Results should be sorted by score descending
        assert results[0][1] >= results[1][1]

    def test_score_calculation(self):
        """Test BM25 score calculation."""
        bm25 = BM25()
        documents = ["قانون العقوبات", "مرسوم جمهوري"]
        bm25.fit(documents)

        score1 = bm25.score("قانون", 0)
        score2 = bm25.score("قانون", 1)

        # First document contains "قانون", should score higher
        assert score1 > score2

    def test_empty_query(self):
        """Test handling of empty query."""
        bm25 = BM25()
        bm25.fit(["قانون"])

        results = bm25.search("", top_k=5)
        assert len(results) == 0


class TestInMemoryVectorStore:
    """Tests for in-memory vector store."""

    def test_add_embeddings(self):
        """Test adding embeddings to store."""
        store = InMemoryVectorStore(embedding_dimension=4)

        embeddings = [
            EmbeddingResult(
                chunk_id="1",
                embedding=np.array([1.0, 0.0, 0.0, 0.0]),
                text="قانون",
                metadata={"document_type": "law"},
            ),
            EmbeddingResult(
                chunk_id="2",
                embedding=np.array([0.0, 1.0, 0.0, 0.0]),
                text="مرسوم",
                metadata={"document_type": "decree"},
            ),
        ]

        count = store.add_embeddings(embeddings)

        assert count == 2
        assert store.count() == 2

    def test_search_returns_similar(self):
        """Test that search returns similar vectors."""
        store = InMemoryVectorStore(embedding_dimension=4)

        embeddings = [
            EmbeddingResult(
                chunk_id="1",
                embedding=np.array([1.0, 0.0, 0.0, 0.0]),
                text="قانون العقوبات",
                metadata={},
            ),
            EmbeddingResult(
                chunk_id="2",
                embedding=np.array([0.9, 0.1, 0.0, 0.0]),
                text="قانون المدني",
                metadata={},
            ),
            EmbeddingResult(
                chunk_id="3",
                embedding=np.array([0.0, 0.0, 1.0, 0.0]),
                text="مرسوم جمهوري",
                metadata={},
            ),
        ]
        store.add_embeddings(embeddings)

        # Search for vector similar to first two
        query = np.array([1.0, 0.0, 0.0, 0.0])
        results = store.search(query, top_k=2)

        assert len(results) == 2
        # First result should be most similar
        assert results[0]["chunk_id"] == "1"

    def test_search_with_filters(self):
        """Test search with metadata filters."""
        store = InMemoryVectorStore(embedding_dimension=4)

        embeddings = [
            EmbeddingResult(
                chunk_id="1",
                embedding=np.array([1.0, 0.0, 0.0, 0.0]),
                text="قانون",
                metadata={"document_type": "law"},
            ),
            EmbeddingResult(
                chunk_id="2",
                embedding=np.array([0.9, 0.1, 0.0, 0.0]),
                text="مرسوم",
                metadata={"document_type": "decree"},
            ),
        ]
        store.add_embeddings(embeddings)

        query = np.array([1.0, 0.0, 0.0, 0.0])
        results = store.search(query, top_k=10, filters={"document_type": "decree"})

        assert len(results) == 1
        assert results[0]["document_type"] == "decree"


class TestRetriever:
    """Tests for hybrid retriever."""

    @pytest.fixture
    def mock_embedder(self):
        """Create mock embedder."""
        embedder = Mock()
        embedder.embed_query.return_value = np.array([1.0, 0.0, 0.0, 0.0])
        return embedder

    @pytest.fixture
    def vector_store_with_data(self):
        """Create vector store with test data."""
        store = InMemoryVectorStore(embedding_dimension=4)

        embeddings = [
            EmbeddingResult(
                chunk_id="1",
                embedding=np.array([1.0, 0.0, 0.0, 0.0]),
                text="قانون العقوبات العراقي المادة الأولى",
                metadata={
                    "document_name": "4744.pdf",
                    "document_number": "4744",
                    "document_type": "law",
                    "article_number": "1",
                    "page_numbers": [1],
                    "chunk_type": "article",
                },
            ),
            EmbeddingResult(
                chunk_id="2",
                embedding=np.array([0.8, 0.2, 0.0, 0.0]),
                text="قانون الأحوال الشخصية",
                metadata={
                    "document_name": "4745.pdf",
                    "document_number": "4745",
                    "document_type": "law",
                    "article_number": "1",
                    "page_numbers": [1],
                    "chunk_type": "article",
                },
            ),
        ]
        store.add_embeddings(embeddings)
        return store

    def test_search_returns_results(self, mock_embedder, vector_store_with_data):
        """Test that retriever returns search results."""
        retriever = Retriever(
            embedder=mock_embedder,
            vector_store=vector_store_with_data,
            use_hybrid=False,
        )

        results = retriever.search("قانون العقوبات", top_k=2)

        assert len(results) == 2
        assert isinstance(results[0], SearchResult)
        assert results[0].document_name == "4744.pdf"

    def test_hybrid_search(self, mock_embedder, vector_store_with_data):
        """Test hybrid search with BM25."""
        retriever = Retriever(
            embedder=mock_embedder,
            vector_store=vector_store_with_data,
            use_hybrid=True,
        )

        # Build BM25 index
        documents = [
            {"chunk_id": "1", "text": "قانون العقوبات العراقي"},
            {"chunk_id": "2", "text": "قانون الأحوال الشخصية"},
        ]
        retriever.build_keyword_index(documents)

        results = retriever.search("قانون العقوبات", top_k=2)

        assert len(results) > 0
        # Results should have both semantic and keyword scores
        assert hasattr(results[0], 'semantic_score')
        assert hasattr(results[0], 'keyword_score')

    def test_preprocess_query(self, mock_embedder, vector_store_with_data):
        """Test query preprocessing."""
        retriever = Retriever(
            embedder=mock_embedder,
            vector_store=vector_store_with_data,
        )

        # Should remove stop words
        processed = retriever._preprocess_query("ما هو القانون في العراق")
        assert "ما" not in processed or "هو" not in processed

    def test_search_with_filters(self, mock_embedder, vector_store_with_data):
        """Test search with metadata filters."""
        retriever = Retriever(
            embedder=mock_embedder,
            vector_store=vector_store_with_data,
            use_hybrid=False,
        )

        # Search for specific document
        results = retriever.search(
            "قانون",
            top_k=10,
            filters={"document_number": "4745"},
        )

        assert len(results) == 1
        assert results[0].document_number == "4745"


class TestSearchResult:
    """Tests for SearchResult dataclass."""

    def test_search_result_creation(self):
        """Test creating a search result."""
        result = SearchResult(
            chunk_id="1",
            text="نص قانوني",
            score=0.95,
            document_name="4744.pdf",
            document_number="4744",
            document_type="law",
            article_number="1",
            page_numbers=[1, 2],
            chunk_type="article",
        )

        assert result.chunk_id == "1"
        assert result.score == 0.95
        assert result.page_numbers == [1, 2]
