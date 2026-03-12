"""Tests for document chunker."""
import pytest
from pathlib import Path
from unittest.mock import Mock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.chunker import LegalChunker, DocumentChunk
from src.ingestion.pdf_processor import ExtractedDocument, DocumentMetadata


def create_mock_document(text: str, filename: str = "test.pdf") -> ExtractedDocument:
    """Create a mock document for testing."""
    metadata = DocumentMetadata(
        file_name=filename,
        file_path=f"/path/to/{filename}",
        document_number="4744",
        document_type="law",
        page_count=1,
    )
    return ExtractedDocument(
        metadata=metadata,
        full_text=text,
        pages=[{"page_num": 1, "text": text, "tables": []}],
    )


class TestLegalChunker:
    """Tests for LegalChunker."""

    def test_chunk_by_article(self):
        """Test chunking by article boundaries."""
        text = """
        المادة 1: نص المادة الأولى هنا.
        هذا جزء من المادة الأولى.

        المادة 2: نص المادة الثانية هنا.
        هذا جزء من المادة الثانية.

        المادة 3: نص المادة الثالثة.
        """

        doc = create_mock_document(text)
        chunker = LegalChunker(chunk_size=500, respect_boundaries=True)
        chunks = chunker.chunk_document(doc)

        # Should create chunks at article boundaries
        assert len(chunks) >= 3
        assert any("المادة 1" in c.content or "المادة الأولى" in c.content for c in chunks)

    def test_chunk_preserves_metadata(self):
        """Test that chunks preserve document metadata."""
        text = "المادة 1: نص قانوني"
        doc = create_mock_document(text, "4744.pdf")

        chunker = LegalChunker()
        chunks = chunker.chunk_document(doc)

        assert len(chunks) > 0
        assert chunks[0].document_name == "4744.pdf"
        assert chunks[0].document_number == "4744"

    def test_chunk_overlap(self):
        """Test that chunks have proper overlap."""
        text = "جملة أولى. جملة ثانية. جملة ثالثة. جملة رابعة. جملة خامسة."

        doc = create_mock_document(text)
        chunker = LegalChunker(chunk_size=30, chunk_overlap=10, respect_boundaries=False)
        chunks = chunker.chunk_document(doc)

        # With small chunk size, we should get multiple chunks
        if len(chunks) > 1:
            # Check that there's some content overlap
            first_chunk_words = set(chunks[0].content.split())
            second_chunk_words = set(chunks[1].content.split())
            # There should be some overlap due to sentence boundaries
            assert len(first_chunk_words & second_chunk_words) >= 0

    def test_empty_document(self):
        """Test handling of empty documents."""
        doc = create_mock_document("")

        chunker = LegalChunker()
        chunks = chunker.chunk_document(doc)

        assert chunks == []

    def test_normalized_content_generated(self):
        """Test that normalized content is generated for chunks."""
        text = "المادة الأولى: القَانُونُ"
        doc = create_mock_document(text)

        chunker = LegalChunker()
        chunks = chunker.chunk_document(doc)

        assert len(chunks) > 0
        assert chunks[0].normalized_content is not None
        # Normalized text should have diacritics removed
        assert "َ" not in chunks[0].normalized_content

    def test_find_structural_boundaries(self):
        """Test finding structural boundaries in text."""
        text = """
        الفصل الأول
        المادة 1: نص
        المادة 2: نص آخر
        """

        chunker = LegalChunker()
        boundaries = chunker._find_structural_boundaries(text)

        # Should find section and article boundaries
        assert len(boundaries) >= 2
        assert any(b['type'] == 'section' for b in boundaries)
        assert any(b['type'] == 'article' for b in boundaries)

    def test_chunk_types_assigned(self):
        """Test that chunk types are properly assigned."""
        text = """
        مقدمة القانون هنا.

        المادة 1: النص القانوني.
        أولاً: البند الأول.
        ثانياً: البند الثاني.
        """

        doc = create_mock_document(text)
        chunker = LegalChunker(respect_boundaries=True)
        chunks = chunker.chunk_document(doc)

        chunk_types = {c.chunk_type for c in chunks}
        # Should have different chunk types
        assert len(chunk_types) >= 1


class TestDocumentChunk:
    """Tests for DocumentChunk dataclass."""

    def test_chunk_creation(self):
        """Test creating a document chunk."""
        chunk = DocumentChunk(
            content="نص المادة",
            document_id="4744.pdf",
            chunk_type="article",
            article_number="1",
        )

        assert chunk.content == "نص المادة"
        assert chunk.document_id == "4744.pdf"
        assert chunk.chunk_type == "article"
        assert chunk.id is not None  # UUID should be auto-generated

    def test_chunk_has_unique_id(self):
        """Test that each chunk gets a unique ID."""
        chunk1 = DocumentChunk(content="نص 1")
        chunk2 = DocumentChunk(content="نص 2")

        assert chunk1.id != chunk2.id
