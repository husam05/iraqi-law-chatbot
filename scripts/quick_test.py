#!/usr/bin/env python3
"""Quick test script to demonstrate the Iraqi Law Chatbot.

This script processes a few PDFs and lets you ask questions interactively.
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.ingestion.pdf_processor import PDFProcessor
from src.ingestion.chunker import LegalChunker

# Default source directory
DEFAULT_SOURCE = Path("/home/ai/Desktop/low/القوانين العراقية/القوانين العراقية")


def main():
    print("=" * 60)
    print("  Iraqi Law Chatbot - Quick Test")
    print("=" * 60)

    source_dir = DEFAULT_SOURCE
    if not source_dir.exists():
        print(f"❌ Source directory not found: {source_dir}")
        return

    # Get list of PDFs
    pdf_files = sorted(source_dir.glob("*.pdf"))[:3]  # Test with first 3 files

    print(f"\n📁 Testing with {len(pdf_files)} PDF files:")
    for pdf in pdf_files:
        print(f"   - {pdf.name}")

    # Process PDFs
    print("\n📄 Step 1: Extracting text from PDFs...")
    processor = PDFProcessor()
    documents = []

    for pdf_path in pdf_files:
        try:
            doc = processor.extract_text_from_pdf(pdf_path)
            documents.append(doc)
            print(f"   ✅ {pdf_path.name}: {doc.metadata.page_count} pages, type: {doc.metadata.document_type or 'unknown'}")
        except Exception as e:
            print(f"   ❌ {pdf_path.name}: {e}")

    if not documents:
        print("❌ No documents processed")
        return

    # Chunk documents
    print("\n✂️  Step 2: Chunking documents...")
    chunker = LegalChunker(chunk_size=800, chunk_overlap=150)
    all_chunks = []

    for doc in documents:
        chunks = chunker.chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"   📑 {doc.metadata.file_name}: {len(chunks)} chunks")

    print(f"\n   Total chunks: {len(all_chunks)}")

    # Show sample chunks
    print("\n📝 Sample chunks:")
    for i, chunk in enumerate(all_chunks[:3]):
        print(f"\n   --- Chunk {i+1} ({chunk.chunk_type}) ---")
        preview = chunk.content[:200].replace('\n', ' ')
        print(f"   {preview}...")
        if chunk.article_number:
            print(f"   Article: {chunk.article_number}")

    # Interactive search (simple keyword-based)
    print("\n" + "=" * 60)
    print("  Interactive Search (keyword-based demo)")
    print("=" * 60)
    print("  Type a search term in Arabic or English, or 'quit' to exit")
    print()

    while True:
        query = input("🔍 Search: ").strip()
        if query.lower() in ['quit', 'exit', 'q']:
            break

        if not query:
            continue

        # Simple keyword search
        results = []
        query_lower = query.lower()

        for chunk in all_chunks:
            if query in chunk.content or query_lower in chunk.content.lower():
                results.append(chunk)

        if results:
            print(f"\n   Found {len(results)} matching chunks:\n")
            for i, chunk in enumerate(results[:5]):
                print(f"   [{i+1}] {chunk.document_name}")
                if chunk.article_number:
                    print(f"       المادة {chunk.article_number}")

                # Find and highlight the match
                idx = chunk.content.lower().find(query_lower)
                if idx == -1:
                    idx = chunk.content.find(query)

                start = max(0, idx - 50)
                end = min(len(chunk.content), idx + len(query) + 100)
                snippet = chunk.content[start:end].replace('\n', ' ')
                print(f"       ...{snippet}...")
                print()
        else:
            print(f"\n   No results found for: {query}\n")

    print("\n👋 Goodbye!")


if __name__ == "__main__":
    main()
