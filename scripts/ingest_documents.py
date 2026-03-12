#!/usr/bin/env python3
"""Document ingestion script for Iraqi Law Chatbot.

This script processes PDF documents, chunks them, generates embeddings,
and stores them in the vector database.

Usage:
    python scripts/ingest_documents.py --source /path/to/pdfs
    python scripts/ingest_documents.py --source /path/to/pdfs --rebuild
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from loguru import logger

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import settings, PROCESSED_DATA_DIR
from src.ingestion.pdf_processor import PDFProcessor
from src.ingestion.chunker import LegalChunker
from src.embeddings.embedder import Embedder
from src.retrieval.vector_store import VectorStore, VectorStoreConfig, InMemoryVectorStore


def setup_logging(log_level: str = "INFO"):
    """Configure logging."""
    logger.remove()
    logger.add(
        sys.stderr,
        level=log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    )
    logger.add(
        PROCESSED_DATA_DIR / "ingestion.log",
        level="DEBUG",
        rotation="10 MB",
    )


def process_documents(source_dir: Path) -> list:
    """Extract text from all PDFs in source directory.

    Args:
        source_dir: Directory containing PDF files

    Returns:
        List of ExtractedDocument objects
    """
    logger.info(f"Processing PDFs from: {source_dir}")

    processor = PDFProcessor(source_dir)
    documents = processor.process_directory()

    logger.info(f"Processed {len(documents)} documents")
    return documents


def chunk_documents(documents: list) -> list:
    """Chunk all documents.

    Args:
        documents: List of ExtractedDocument objects

    Returns:
        List of DocumentChunk objects
    """
    logger.info("Chunking documents...")

    chunker = LegalChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        respect_boundaries=True,
    )

    all_chunks = []
    for doc in tqdm(documents, desc="Chunking"):
        chunks = chunker.chunk_document(doc)
        all_chunks.extend(chunks)

    logger.info(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
    return all_chunks


def generate_embeddings(chunks: list, embedder: Embedder) -> list:
    """Generate embeddings for all chunks.

    Args:
        chunks: List of DocumentChunk objects
        embedder: Embedder instance

    Returns:
        List of EmbeddingResult objects
    """
    logger.info(f"Generating embeddings for {len(chunks)} chunks...")

    embeddings = embedder.embed_chunks(
        chunks,
        batch_size=32,
        show_progress=True,
    )

    logger.info(f"Generated {len(embeddings)} embeddings")
    return embeddings


def store_embeddings(embeddings: list, vector_store) -> int:
    """Store embeddings in vector database.

    Args:
        embeddings: List of EmbeddingResult objects
        vector_store: Vector store instance

    Returns:
        Number of embeddings stored
    """
    logger.info(f"Storing {len(embeddings)} embeddings...")

    # InMemoryVectorStore doesn't support batch_size parameter
    if hasattr(vector_store, 'client'):  # Qdrant VectorStore
        count = vector_store.add_embeddings(embeddings, batch_size=100)
    else:  # InMemoryVectorStore
        count = vector_store.add_embeddings(embeddings)

    logger.info(f"Stored {count} embeddings")
    return count


def save_metadata(documents: list, chunks: list, output_dir: Path):
    """Save metadata about processed documents.

    Args:
        documents: List of processed documents
        chunks: List of document chunks
        output_dir: Directory to save metadata
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Document metadata
    doc_metadata = []
    for doc in documents:
        doc_metadata.append({
            "file_name": doc.metadata.file_name,
            "document_number": doc.metadata.document_number,
            "document_type": doc.metadata.document_type,
            "issue_date": doc.metadata.issue_date,
            "page_count": doc.metadata.page_count,
            "file_size_bytes": doc.metadata.file_size_bytes,
        })

    with open(output_dir / "documents.json", "w", encoding="utf-8") as f:
        json.dump(doc_metadata, f, ensure_ascii=False, indent=2)

    # Chunk statistics
    chunk_stats = {
        "total_chunks": len(chunks),
        "chunks_by_type": {},
        "chunks_by_document": {},
    }

    for chunk in chunks:
        # By type
        chunk_type = chunk.chunk_type
        chunk_stats["chunks_by_type"][chunk_type] = (
            chunk_stats["chunks_by_type"].get(chunk_type, 0) + 1
        )

        # By document
        doc_name = chunk.document_name
        chunk_stats["chunks_by_document"][doc_name] = (
            chunk_stats["chunks_by_document"].get(doc_name, 0) + 1
        )

    with open(output_dir / "chunk_stats.json", "w", encoding="utf-8") as f:
        json.dump(chunk_stats, f, ensure_ascii=False, indent=2)

    # Ingestion summary
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_documents": len(documents),
        "total_chunks": len(chunks),
        "total_pages": sum(d.metadata.page_count for d in documents),
        "total_size_mb": sum(d.metadata.file_size_bytes for d in documents) / (1024 * 1024),
    }

    with open(output_dir / "ingestion_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info(f"Metadata saved to {output_dir}")


def main():
    """Main ingestion pipeline."""
    parser = argparse.ArgumentParser(
        description="Ingest Iraqi legal documents into the chatbot system"
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to directory containing PDF files",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the entire index (delete existing data)",
    )
    parser.add_argument(
        "--use-memory-store",
        action="store_true",
        help="Use in-memory vector store instead of Qdrant",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    parser.add_argument(
        "--embedding-model",
        default=settings.embedding_model,
        help="Embedding model to use",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level)

    logger.info("=" * 60)
    logger.info("Iraqi Law Document Ingestion Pipeline")
    logger.info("=" * 60)

    # Validate source directory
    if not args.source.exists():
        logger.error(f"Source directory not found: {args.source}")
        sys.exit(1)

    pdf_count = len(list(args.source.glob("*.pdf")))
    if pdf_count == 0:
        logger.error(f"No PDF files found in: {args.source}")
        sys.exit(1)

    logger.info(f"Found {pdf_count} PDF files")

    # Initialize components
    logger.info("Initializing components...")

    # Embedder
    embedder = Embedder(
        model_name=args.embedding_model,
        device=None,  # Auto-detect
    )

    # Vector store
    if args.use_memory_store:
        logger.info("Using in-memory vector store")
        vector_store = InMemoryVectorStore(
            embedding_dimension=embedder.embedding_dimension
        )
    else:
        try:
            config = VectorStoreConfig(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection_name=settings.qdrant_collection,
                embedding_dimension=embedder.embedding_dimension,
            )
            vector_store = VectorStore(config)

            if args.rebuild:
                logger.warning("Rebuilding index - deleting existing data")
                vector_store.delete_collection()
                vector_store._ensure_collection()

        except Exception as e:
            logger.warning(f"Could not connect to Qdrant: {e}")
            logger.info("Falling back to in-memory store")
            vector_store = InMemoryVectorStore(
                embedding_dimension=embedder.embedding_dimension
            )

    # Process documents
    logger.info("-" * 40)
    logger.info("Step 1: Processing PDF documents")
    documents = process_documents(args.source)

    if not documents:
        logger.error("No documents processed")
        sys.exit(1)

    # Chunk documents
    logger.info("-" * 40)
    logger.info("Step 2: Chunking documents")
    chunks = chunk_documents(documents)

    if not chunks:
        logger.error("No chunks created")
        sys.exit(1)

    # Generate embeddings
    logger.info("-" * 40)
    logger.info("Step 3: Generating embeddings")
    embeddings = generate_embeddings(chunks, embedder)

    # Store embeddings
    logger.info("-" * 40)
    logger.info("Step 4: Storing embeddings")
    stored_count = store_embeddings(embeddings, vector_store)

    # Save metadata
    logger.info("-" * 40)
    logger.info("Step 5: Saving metadata")
    save_metadata(documents, chunks, PROCESSED_DATA_DIR)

    # Summary
    logger.info("=" * 60)
    logger.info("Ingestion Complete!")
    logger.info(f"  Documents processed: {len(documents)}")
    logger.info(f"  Chunks created: {len(chunks)}")
    logger.info(f"  Embeddings stored: {stored_count}")
    logger.info(f"  Vector store count: {vector_store.count()}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
