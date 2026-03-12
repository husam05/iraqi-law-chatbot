"""Legal document chunker with structure-aware splitting for Iraqi laws."""
import re
from dataclasses import dataclass, field
from typing import Optional
from uuid import uuid4
from loguru import logger

from .pdf_processor import ExtractedDocument, normalize_arabic_text


@dataclass
class DocumentChunk:
    """A chunk of legal document with metadata."""

    id: str = field(default_factory=lambda: str(uuid4()))
    content: str = ""
    normalized_content: str = ""  # For embedding

    # Source information
    document_id: str = ""
    document_name: str = ""
    document_type: Optional[str] = None
    document_number: Optional[str] = None

    # Position in document
    page_numbers: list[int] = field(default_factory=list)
    chunk_index: int = 0

    # Legal structure
    article_number: Optional[str] = None  # رقم المادة
    section_title: Optional[str] = None  # عنوان القسم
    clause_numbers: list[str] = field(default_factory=list)  # أولاً، ثانياً

    # Chunk type
    chunk_type: str = "text"  # article, clause, header, preamble, text


class LegalChunker:
    """Intelligent chunker for Iraqi legal documents."""

    # Article patterns
    ARTICLE_PATTERNS = [
        r'(?:^|\n)\s*(المادة)\s*[\-\–\:]*\s*(\d+|الأولى|الثانية|الثالثة|الرابعة|الخامسة)',
        r'(?:^|\n)\s*(مادة)\s*[\-\–\:]*\s*(\d+)',
        r'(?:^|\n)\s*\(المادة\s*(\d+)\)',
    ]

    # Clause patterns (أولاً، ثانياً، etc.)
    CLAUSE_PATTERNS = [
        r'(?:^|\n)\s*(أولاً|ثانياً|ثالثاً|رابعاً|خامساً|سادساً|سابعاً|ثامناً|تاسعاً|عاشراً)',
        r'(?:^|\n)\s*(\d+)\s*[\-\–\.]\s*',
        r'(?:^|\n)\s*([أ-ي])\s*[\-\–\.]\s*',
    ]

    # Section/Chapter patterns
    SECTION_PATTERNS = [
        r'(?:^|\n)\s*(الفصل|الباب|القسم)\s*(الأول|الثاني|الثالث|الرابع|الخامس|\d+)',
        r'(?:^|\n)\s*(Chapter|Section)\s*(\d+|One|Two|Three)',
    ]

    # Document type markers
    DOCUMENT_MARKERS = [
        r'(?:^|\n)\s*(قانون\s*رقم)\s*\(?\s*(\d+)\s*\)?',
        r'(?:^|\n)\s*(مرسوم\s*جمهوري\s*رقم)\s*\(?\s*(\d+)\s*\)?',
        r'(?:^|\n)\s*(أمر\s*رقم)\s*\(?\s*(\d+)\s*\)?',
        r'(?:^|\n)\s*(قرار\s*رقم)\s*\(?\s*(\d+)\s*\)?',
        r'(?:^|\n)\s*(تعليمات\s*رقم)\s*\(?\s*(\d+)\s*\)?',
    ]

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        respect_boundaries: bool = True,
    ):
        """Initialize the legal document chunker.

        Args:
            chunk_size: Target size for chunks (in characters)
            chunk_overlap: Overlap between consecutive chunks
            respect_boundaries: Whether to respect legal structure boundaries
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.respect_boundaries = respect_boundaries

    def chunk_document(self, document: ExtractedDocument) -> list[DocumentChunk]:
        """Chunk a document with legal structure awareness.

        Args:
            document: Extracted document to chunk

        Returns:
            List of DocumentChunk objects
        """
        logger.info(f"Chunking document: {document.metadata.file_name}")

        text = document.full_text
        if not text.strip():
            logger.warning(f"Empty document: {document.metadata.file_name}")
            return []

        # Find all structural boundaries
        boundaries = self._find_structural_boundaries(text)

        if self.respect_boundaries and boundaries:
            chunks = self._chunk_by_structure(text, boundaries, document)
        else:
            chunks = self._chunk_by_size(text, document)

        # Add page number information
        self._assign_page_numbers(chunks, document)

        logger.info(f"Created {len(chunks)} chunks from {document.metadata.file_name}")
        return chunks

    def _find_structural_boundaries(self, text: str) -> list[dict]:
        """Find all legal structure boundaries in text.

        Args:
            text: Document text

        Returns:
            List of boundary dictionaries with position and type
        """
        boundaries = []

        # Find articles
        for pattern in self.ARTICLE_PATTERNS:
            for match in re.finditer(pattern, text, re.MULTILINE):
                boundaries.append({
                    'start': match.start(),
                    'end': match.end(),
                    'type': 'article',
                    'text': match.group(0).strip(),
                    'number': match.group(2) if match.lastindex >= 2 else None,
                })

        # Find sections/chapters
        for pattern in self.SECTION_PATTERNS:
            for match in re.finditer(pattern, text, re.MULTILINE):
                boundaries.append({
                    'start': match.start(),
                    'end': match.end(),
                    'type': 'section',
                    'text': match.group(0).strip(),
                    'number': match.group(2) if match.lastindex >= 2 else None,
                })

        # Find document markers
        for pattern in self.DOCUMENT_MARKERS:
            for match in re.finditer(pattern, text, re.MULTILINE):
                boundaries.append({
                    'start': match.start(),
                    'end': match.end(),
                    'type': 'document_header',
                    'text': match.group(0).strip(),
                    'number': match.group(2) if match.lastindex >= 2 else None,
                })

        # Sort by position
        boundaries.sort(key=lambda x: x['start'])
        return boundaries

    def _chunk_by_structure(
        self,
        text: str,
        boundaries: list[dict],
        document: ExtractedDocument,
    ) -> list[DocumentChunk]:
        """Chunk document respecting legal structure boundaries.

        Args:
            text: Document text
            boundaries: List of structural boundaries
            document: Original document

        Returns:
            List of DocumentChunk objects
        """
        chunks = []
        current_article = None
        current_section = None

        # Add initial segment if there's content before first boundary
        if boundaries and boundaries[0]['start'] > 0:
            preamble_text = text[:boundaries[0]['start']].strip()
            if preamble_text:
                chunk = self._create_chunk(
                    content=preamble_text,
                    document=document,
                    chunk_index=len(chunks),
                    chunk_type='preamble',
                )
                chunks.append(chunk)

        # Process each boundary segment
        for i, boundary in enumerate(boundaries):
            start = boundary['start']
            end = boundaries[i + 1]['start'] if i + 1 < len(boundaries) else len(text)

            segment_text = text[start:end].strip()
            if not segment_text:
                continue

            # Update current context
            if boundary['type'] == 'section':
                current_section = boundary['text']
            elif boundary['type'] == 'article':
                current_article = boundary['number']

            # If segment is too large, split it further
            if len(segment_text) > self.chunk_size * 2:
                sub_chunks = self._split_large_segment(
                    segment_text,
                    document=document,
                    base_index=len(chunks),
                    article_number=current_article,
                    section_title=current_section,
                    chunk_type=boundary['type'],
                )
                chunks.extend(sub_chunks)
            else:
                chunk = self._create_chunk(
                    content=segment_text,
                    document=document,
                    chunk_index=len(chunks),
                    chunk_type=boundary['type'],
                    article_number=current_article,
                    section_title=current_section,
                )
                chunks.append(chunk)

        return chunks

    def _split_large_segment(
        self,
        text: str,
        document: ExtractedDocument,
        base_index: int,
        article_number: Optional[str] = None,
        section_title: Optional[str] = None,
        chunk_type: str = "text",
    ) -> list[DocumentChunk]:
        """Split a large segment into smaller chunks with overlap.

        Args:
            text: Text to split
            document: Source document
            base_index: Starting chunk index
            article_number: Current article number
            section_title: Current section title
            chunk_type: Type of chunk

        Returns:
            List of DocumentChunk objects
        """
        chunks = []

        # Try to split on clause boundaries first
        clause_splits = self._find_clause_boundaries(text)

        if clause_splits:
            for i, (clause_start, clause_end, clause_num) in enumerate(clause_splits):
                clause_text = text[clause_start:clause_end].strip()
                if clause_text:
                    chunk = self._create_chunk(
                        content=clause_text,
                        document=document,
                        chunk_index=base_index + i,
                        chunk_type='clause',
                        article_number=article_number,
                        section_title=section_title,
                        clause_numbers=[clause_num] if clause_num else [],
                    )
                    chunks.append(chunk)
        else:
            # Fall back to sentence-based splitting
            chunks = self._chunk_by_size_with_context(
                text=text,
                document=document,
                base_index=base_index,
                article_number=article_number,
                section_title=section_title,
                chunk_type=chunk_type,
            )

        return chunks

    def _find_clause_boundaries(self, text: str) -> list[tuple[int, int, Optional[str]]]:
        """Find clause boundaries within text.

        Args:
            text: Text to analyze

        Returns:
            List of (start, end, clause_number) tuples
        """
        boundaries = []

        for pattern in self.CLAUSE_PATTERNS:
            for match in re.finditer(pattern, text, re.MULTILINE):
                boundaries.append((match.start(), match.group(1)))

        if not boundaries:
            return []

        # Sort by position
        boundaries.sort(key=lambda x: x[0])

        # Create ranges
        ranges = []
        for i, (start, clause_num) in enumerate(boundaries):
            end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
            ranges.append((start, end, clause_num))

        return ranges

    def _chunk_by_size(
        self,
        text: str,
        document: ExtractedDocument,
    ) -> list[DocumentChunk]:
        """Simple size-based chunking with overlap.

        Args:
            text: Document text
            document: Original document

        Returns:
            List of DocumentChunk objects
        """
        chunks = []

        # Split on sentence boundaries (Arabic uses similar punctuation)
        sentences = re.split(r'(?<=[.!?؟。])\s+', text)

        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence)

            if current_length + sentence_length > self.chunk_size and current_chunk:
                # Create chunk
                chunk_text = ' '.join(current_chunk)
                chunk = self._create_chunk(
                    content=chunk_text,
                    document=document,
                    chunk_index=len(chunks),
                    chunk_type='text',
                )
                chunks.append(chunk)

                # Start new chunk with overlap
                overlap_sentences = []
                overlap_length = 0
                for s in reversed(current_chunk):
                    if overlap_length + len(s) <= self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_length += len(s)
                    else:
                        break

                current_chunk = overlap_sentences
                current_length = overlap_length

            current_chunk.append(sentence)
            current_length += sentence_length

        # Don't forget the last chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunk = self._create_chunk(
                content=chunk_text,
                document=document,
                chunk_index=len(chunks),
                chunk_type='text',
            )
            chunks.append(chunk)

        return chunks

    def _chunk_by_size_with_context(
        self,
        text: str,
        document: ExtractedDocument,
        base_index: int,
        article_number: Optional[str] = None,
        section_title: Optional[str] = None,
        chunk_type: str = "text",
    ) -> list[DocumentChunk]:
        """Size-based chunking preserving context.

        Args:
            text: Text to chunk
            document: Source document
            base_index: Starting chunk index
            article_number: Current article number
            section_title: Current section title
            chunk_type: Type of chunk

        Returns:
            List of DocumentChunk objects
        """
        chunks = []
        sentences = re.split(r'(?<=[.!?؟。])\s+', text)

        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence)

            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunk = self._create_chunk(
                    content=chunk_text,
                    document=document,
                    chunk_index=base_index + len(chunks),
                    chunk_type=chunk_type,
                    article_number=article_number,
                    section_title=section_title,
                )
                chunks.append(chunk)

                # Overlap
                overlap_sentences = []
                overlap_length = 0
                for s in reversed(current_chunk):
                    if overlap_length + len(s) <= self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_length += len(s)
                    else:
                        break

                current_chunk = overlap_sentences
                current_length = overlap_length

            current_chunk.append(sentence)
            current_length += sentence_length

        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunk = self._create_chunk(
                content=chunk_text,
                document=document,
                chunk_index=base_index + len(chunks),
                chunk_type=chunk_type,
                article_number=article_number,
                section_title=section_title,
            )
            chunks.append(chunk)

        return chunks

    def _create_chunk(
        self,
        content: str,
        document: ExtractedDocument,
        chunk_index: int,
        chunk_type: str = "text",
        article_number: Optional[str] = None,
        section_title: Optional[str] = None,
        clause_numbers: Optional[list[str]] = None,
    ) -> DocumentChunk:
        """Create a DocumentChunk with all metadata.

        Args:
            content: Chunk text content
            document: Source document
            chunk_index: Index of this chunk
            chunk_type: Type of chunk
            article_number: Article number if applicable
            section_title: Section title if applicable
            clause_numbers: List of clause identifiers

        Returns:
            DocumentChunk object
        """
        return DocumentChunk(
            content=content,
            normalized_content=normalize_arabic_text(content),
            document_id=document.metadata.file_name,
            document_name=document.metadata.file_name,
            document_type=document.metadata.document_type,
            document_number=document.metadata.document_number,
            chunk_index=chunk_index,
            chunk_type=chunk_type,
            article_number=article_number,
            section_title=section_title,
            clause_numbers=clause_numbers or [],
        )

    def _assign_page_numbers(
        self,
        chunks: list[DocumentChunk],
        document: ExtractedDocument,
    ) -> None:
        """Assign page numbers to chunks based on content matching.

        Args:
            chunks: List of chunks to update
            document: Original document with page information
        """
        for chunk in chunks:
            # Simple heuristic: find which pages contain part of the chunk content
            chunk_start = chunk.content[:100]  # First 100 chars
            page_nums = []

            for page in document.pages:
                if chunk_start in page['text']:
                    page_nums.append(page['page_num'])

            chunk.page_numbers = page_nums if page_nums else [1]  # Default to page 1
