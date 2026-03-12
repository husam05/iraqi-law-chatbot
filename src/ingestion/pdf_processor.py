"""PDF text extraction and metadata parsing for Iraqi legal documents."""
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime
import pdfplumber
import fitz  # PyMuPDF fallback
from loguru import logger


@dataclass
class DocumentMetadata:
    """Metadata extracted from an Iraqi legal document."""

    file_name: str
    file_path: str
    document_number: Optional[str] = None  # رقم العدد
    issue_date: Optional[str] = None  # تاريخ الاصدار
    hijri_date: Optional[str] = None  # التاريخ الهجري
    document_type: Optional[str] = None  # نوع الوثيقة (قانون، مرسوم، تعليمات)
    page_count: int = 0
    file_size_bytes: int = 0
    extracted_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ExtractedDocument:
    """Container for extracted document content and metadata."""

    metadata: DocumentMetadata
    full_text: str
    pages: list[dict]  # List of {page_num, text, tables}


class PDFProcessor:
    """Processor for extracting text and metadata from Iraqi legal PDFs."""

    # Arabic patterns for metadata extraction
    ISSUE_NUMBER_PATTERNS = [
        r'العدد\s*[:\-]?\s*(\d+)',  # العدد: 4744
        r'رقم\s*العدد\s*[:\-]?\s*(\d+)',  # رقم العدد: 4744
        r'العدد\s*\(?\s*(\d+)\s*\)?',  # العدد (4744)
    ]

    DATE_PATTERNS = [
        # Gregorian dates
        r'(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})',  # 15/03/2023
        r'(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})',  # 2023/03/15
        # Arabic month names
        r'(\d{1,2})\s*(كانون الثاني|شباط|آذار|نيسان|أيار|حزيران|تموز|آب|أيلول|تشرين الأول|تشرين الثاني|كانون الأول)\s*(\d{4})',
    ]

    DOCUMENT_TYPE_KEYWORDS = {
        'قانون': 'law',
        'مرسوم': 'decree',
        'تعليمات': 'instructions',
        'نظام': 'regulation',
        'أمر': 'order',
        'قرار': 'decision',
        'اتفاقية': 'agreement',
        'معاهدة': 'treaty',
        'دستور': 'constitution',
    }

    def __init__(self, source_dir: Optional[Path] = None):
        """Initialize the PDF processor.

        Args:
            source_dir: Directory containing source PDF files
        """
        self.source_dir = source_dir

    def extract_text_from_pdf(self, pdf_path: Path) -> ExtractedDocument:
        """Extract text and metadata from a single PDF file.

        Uses pdfplumber for extraction, then fixes reversed Arabic text.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            ExtractedDocument containing text and metadata
        """
        logger.info(f"Processing PDF: {pdf_path.name}")

        try:
            pages = []
            full_text_parts = []
            page_count = 0

            # Use pdfplumber for better Arabic text extraction
            with pdfplumber.open(pdf_path) as pdf:
                page_count = len(pdf.pages)
                for page_num, page in enumerate(pdf.pages, start=1):
                    raw_text = page.extract_text() or ""

                    # Fix reversed Arabic text from PDF extraction
                    text = fix_arabic_text(raw_text)

                    # Extract tables if present
                    tables = self._extract_tables_pdfplumber(page)

                    pages.append({
                        "page_num": page_num,
                        "text": text,
                        "tables": tables,
                    })
                    full_text_parts.append(text)

            full_text = "\n\n".join(full_text_parts)

            # Extract metadata
            metadata = self._extract_metadata(
                pdf_path=pdf_path,
                full_text=full_text,
                page_count=page_count,
            )

            return ExtractedDocument(
                metadata=metadata,
                full_text=full_text,
                pages=pages,
            )

        except Exception as e:
            logger.error(f"Error processing {pdf_path.name}: {e}")
            raise

    def _extract_tables_pdfplumber(self, page) -> list[list[list[str]]]:
        """Extract tables from a pdfplumber page.

        Args:
            page: pdfplumber page object

        Returns:
            List of tables, each table is a list of rows
        """
        tables = []
        try:
            extracted = page.extract_tables()
            if extracted:
                for table in extracted:
                    # Fix Arabic text in table cells
                    fixed_table = []
                    for row in table:
                        fixed_row = [fix_arabic_text(cell) if cell else "" for cell in row]
                        fixed_table.append(fixed_row)
                    tables.append(fixed_table)
        except Exception as e:
            logger.debug(f"Table extraction failed: {e}")
        return tables

    def _extract_tables(self, page: fitz.Page) -> list[list[list[str]]]:
        """Extract tables from a PDF page.

        Args:
            page: PyMuPDF page object

        Returns:
            List of tables, each table is a list of rows, each row is a list of cells
        """
        tables = []
        try:
            # Use PyMuPDF's table detection
            tabs = page.find_tables()
            for tab in tabs:
                table_data = tab.extract()
                if table_data:
                    tables.append(table_data)
        except Exception as e:
            logger.debug(f"Table extraction failed: {e}")
        return tables

    def _extract_metadata(
        self,
        pdf_path: Path,
        full_text: str,
        page_count: int,
    ) -> DocumentMetadata:
        """Extract metadata from document content.

        Args:
            pdf_path: Path to the PDF file
            full_text: Full extracted text
            page_count: Number of pages

        Returns:
            DocumentMetadata object
        """
        # Get file info
        file_size = pdf_path.stat().st_size

        # Extract document number from filename or content
        doc_number = self._extract_document_number(pdf_path.stem, full_text)

        # Extract date
        issue_date = self._extract_date(full_text)

        # Detect document type
        doc_type = self._detect_document_type(full_text)

        return DocumentMetadata(
            file_name=pdf_path.name,
            file_path=str(pdf_path.absolute()),
            document_number=doc_number,
            issue_date=issue_date,
            document_type=doc_type,
            page_count=page_count,
            file_size_bytes=file_size,
        )

    def _extract_document_number(self, filename: str, text: str) -> Optional[str]:
        """Extract document/issue number.

        Args:
            filename: PDF filename (without extension)
            text: Document text

        Returns:
            Document number if found
        """
        # Try filename first (e.g., "4744.pdf" -> "4744")
        if filename.isdigit():
            return filename

        # Try content patterns
        for pattern in self.ISSUE_NUMBER_PATTERNS:
            match = re.search(pattern, text)
            if match:
                return match.group(1)

        return None

    def _extract_date(self, text: str) -> Optional[str]:
        """Extract publication date from document.

        Args:
            text: Document text

        Returns:
            Date string if found
        """
        # Look in first 2000 characters (header area)
        header_text = text[:2000]

        for pattern in self.DATE_PATTERNS:
            match = re.search(pattern, header_text)
            if match:
                return match.group(0)

        return None

    def _detect_document_type(self, text: str) -> Optional[str]:
        """Detect the type of legal document.

        Args:
            text: Document text

        Returns:
            Document type if detected
        """
        # Check first 3000 characters
        header_text = text[:3000].lower()

        for arabic_keyword, doc_type in self.DOCUMENT_TYPE_KEYWORDS.items():
            if arabic_keyword in text[:3000]:
                return doc_type

        return None

    def process_directory(
        self,
        source_dir: Optional[Path] = None,
        output_dir: Optional[Path] = None,
    ) -> list[ExtractedDocument]:
        """Process all PDFs in a directory.

        Args:
            source_dir: Directory containing PDFs (uses self.source_dir if not provided)
            output_dir: Directory to save processed documents (optional)

        Returns:
            List of ExtractedDocument objects
        """
        source = source_dir or self.source_dir
        if not source:
            raise ValueError("No source directory specified")

        source = Path(source)
        if not source.exists():
            raise FileNotFoundError(f"Source directory not found: {source}")

        pdf_files = list(source.glob("*.pdf"))
        logger.info(f"Found {len(pdf_files)} PDF files to process")

        documents = []
        for pdf_path in pdf_files:
            try:
                doc = self.extract_text_from_pdf(pdf_path)
                documents.append(doc)
                logger.info(f"Successfully processed: {pdf_path.name}")
            except Exception as e:
                logger.error(f"Failed to process {pdf_path.name}: {e}")
                continue

        logger.info(f"Processed {len(documents)} documents successfully")
        return documents


def fix_arabic_text(text: str) -> str:
    """Fix reversed Arabic text from PDF extraction.

    pdfplumber extracts Arabic TEXT in reversed order, but NUMERALS are correct.
    This function:
    1. Removes CID references and artifacts
    2. Reverses each Arabic word's characters (but not pure numerals)
    3. Reverses word order in Arabic lines

    Args:
        text: Raw extracted text with reversed Arabic

    Returns:
        Properly ordered Arabic text
    """
    if not text:
        return text

    # Remove CID references (embedded font codes)
    text = re.sub(r'\(cid:\d+\)', '', text)

    # Process line by line
    lines = text.split('\n')
    fixed_lines = []

    for line in lines:
        if not line.strip():
            fixed_lines.append(line)
            continue

        words = line.split()
        fixed_words = []

        for word in words:
            # Check if word contains Arabic LETTERS (not just numerals)
            has_arabic_letters = any('\u0600' <= c <= '\u065F' or '\u066A' <= c <= '\u06FF' or '\uFE70' <= c <= '\uFEFF' for c in word)
            # Check if word is ONLY numerals (Arabic-Indic or Western) and punctuation
            is_pure_numeral = all(c in '٠١٢٣٤٥٦٧٨٩0123456789.,-()/' or c.isspace() for c in word)

            if has_arabic_letters and not is_pure_numeral:
                # Reverse Arabic words (but this keeps embedded numerals in place within the word)
                fixed_words.append(word[::-1])
            else:
                # Keep pure numerals and non-Arabic words as-is
                fixed_words.append(word)

        # Reverse word order for lines with Arabic content
        if any('\u0600' <= c <= '\u06FF' or '\uFE70' <= c <= '\uFEFF' for c in ''.join(fixed_words)):
            fixed_lines.append(' '.join(fixed_words[::-1]))
        else:
            fixed_lines.append(' '.join(fixed_words))

    result = '\n'.join(fixed_lines)

    # Clean up excessive whitespace
    result = re.sub(r'[ \t]+', ' ', result)
    result = re.sub(r' *\n *', '\n', result)
    result = re.sub(r'\n{3,}', '\n\n', result)

    return result


def normalize_arabic_text(text: str) -> str:
    """Normalize Arabic text for consistent processing.

    Args:
        text: Raw Arabic text

    Returns:
        Normalized text
    """
    # Remove diacritics (tashkeel)
    arabic_diacritics = re.compile(r'[\u064B-\u065F\u0670]')
    text = arabic_diacritics.sub('', text)

    # Normalize alef variants
    text = re.sub(r'[إأآا]', 'ا', text)

    # Normalize teh marbuta
    text = re.sub(r'ة', 'ه', text)

    # Normalize yeh
    text = re.sub(r'ى', 'ي', text)

    # Remove tatweel (kashida)
    text = re.sub(r'ـ', '', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    return text.strip()
