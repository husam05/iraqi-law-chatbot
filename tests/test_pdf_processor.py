"""Tests for PDF processor."""
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.pdf_processor import (
    PDFProcessor,
    DocumentMetadata,
    ExtractedDocument,
    normalize_arabic_text,
)


class TestNormalizeArabicText:
    """Tests for Arabic text normalization."""

    def test_remove_diacritics(self):
        """Test removal of Arabic diacritics."""
        text = "الْقَانُونُ"
        result = normalize_arabic_text(text)
        assert "ْ" not in result
        assert "َ" not in result
        assert "ُ" not in result

    def test_normalize_alef(self):
        """Test normalization of alef variants."""
        text = "إبراهيم أحمد آدم"
        result = normalize_arabic_text(text)
        assert "إ" not in result
        assert "أ" not in result
        assert "آ" not in result

    def test_normalize_whitespace(self):
        """Test whitespace normalization."""
        text = "قانون   رقم    1"
        result = normalize_arabic_text(text)
        assert "   " not in result
        assert result == "قانون رقم 1"

    def test_remove_tatweel(self):
        """Test removal of tatweel (kashida)."""
        text = "القـــانون"
        result = normalize_arabic_text(text)
        assert "ـ" not in result


class TestPDFProcessor:
    """Tests for PDF processor."""

    def test_extract_document_number_from_filename(self):
        """Test document number extraction from filename."""
        processor = PDFProcessor()
        result = processor._extract_document_number("4744", "some text")
        assert result == "4744"

    def test_extract_document_number_from_content(self):
        """Test document number extraction from content."""
        processor = PDFProcessor()
        text = "العدد: 4800 السنة الخامسة"
        result = processor._extract_document_number("unknown", text)
        assert result == "4800"

    def test_detect_document_type_law(self):
        """Test detection of law document type."""
        processor = PDFProcessor()
        text = "قانون رقم (15) لسنة 2023"
        result = processor._detect_document_type(text)
        assert result == "law"

    def test_detect_document_type_decree(self):
        """Test detection of decree document type."""
        processor = PDFProcessor()
        text = "مرسوم جمهوري رقم 5"
        result = processor._detect_document_type(text)
        assert result == "decree"

    def test_detect_document_type_instructions(self):
        """Test detection of instructions document type."""
        processor = PDFProcessor()
        text = "تعليمات وزارة العدل"
        result = processor._detect_document_type(text)
        assert result == "instructions"

    def test_extract_date_gregorian(self):
        """Test extraction of Gregorian dates."""
        processor = PDFProcessor()
        text = "صدر بتاريخ 15/03/2023 في بغداد"
        result = processor._extract_date(text)
        assert "15/03/2023" in result

    @patch('fitz.open')
    def test_extract_text_from_pdf(self, mock_fitz_open):
        """Test PDF text extraction."""
        # Mock PDF document
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = "المادة الأولى: نص القانون"
        mock_doc.__iter__ = Mock(return_value=iter([mock_page]))
        mock_doc.__len__ = Mock(return_value=1)
        mock_fitz_open.return_value = mock_doc

        processor = PDFProcessor()
        # Create a mock path with stat method
        mock_path = MagicMock()
        mock_path.name = "4744.pdf"
        mock_path.stem = "4744"
        mock_path.stat.return_value.st_size = 1000
        mock_path.absolute.return_value = "/path/to/4744.pdf"

        result = processor.extract_text_from_pdf(mock_path)

        assert isinstance(result, ExtractedDocument)
        assert "المادة الأولى" in result.full_text
        assert result.metadata.file_name == "4744.pdf"


class TestDocumentMetadata:
    """Tests for DocumentMetadata dataclass."""

    def test_metadata_creation(self):
        """Test creating document metadata."""
        metadata = DocumentMetadata(
            file_name="4744.pdf",
            file_path="/path/to/4744.pdf",
            document_number="4744",
            document_type="law",
            page_count=10,
        )

        assert metadata.file_name == "4744.pdf"
        assert metadata.document_number == "4744"
        assert metadata.page_count == 10
        assert metadata.extracted_at is not None
