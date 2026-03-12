"""FastAPI application for Iraqi Law Chatbot."""
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import json
import uuid
import tempfile
import os
from pathlib import Path
from loguru import logger

from src.config import settings
import os

# Set API keys from environment or defaults
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")


# Request/Response Models
class ChatRequest(BaseModel):
    """Chat request model."""
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    filters: Optional[dict] = Field(default=None, description="Metadata filters")
    stream: bool = Field(default=False, description="Enable streaming response")


class ChatResponse(BaseModel):
    """Chat response model."""
    message: str
    sources: list[dict]
    confidence: float
    language: str


class SearchRequest(BaseModel):
    """Document search request."""
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=10, ge=1, le=50)
    filters: Optional[dict] = None


class SearchResult(BaseModel):
    """Single search result."""
    chunk_id: str
    text: str
    score: float
    document_name: str
    document_number: Optional[str]
    article_number: Optional[str]
    page_numbers: list[int]


class SearchResponse(BaseModel):
    """Search response model."""
    results: list[SearchResult]
    total: int
    query: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    document_count: int


class IngestRequest(BaseModel):
    """Document ingestion request."""
    source_dir: str = Field(..., description="Path to PDF source directory")
    rebuild_index: bool = Field(default=False, description="Whether to rebuild the entire index")


class IngestResponse(BaseModel):
    """Ingestion response."""
    status: str
    documents_processed: int
    chunks_created: int
    errors: list[str]


class UploadResponse(BaseModel):
    """Upload response model."""
    upload_id: str
    filename: str
    status: str
    extracted_text: str
    page_count: int
    used_ocr: bool


class AnalyzeRequest(BaseModel):
    """Analysis request model."""
    text: str = Field(..., min_length=10, description="Document text to analyze")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of related laws to find")


class RelatedLaw(BaseModel):
    """Related law information."""
    document_name: str
    article_number: Optional[str]
    text: str
    relevance_score: float


class AnalyzeResponse(BaseModel):
    """Analysis response model."""
    summary: str
    document_type: str
    key_topics: list[str]
    related_laws: list[RelatedLaw]
    legal_notes: list[str]


# Global instances (initialized on startup)
_chatbot = None
_retriever = None
_embedder = None
_vector_store = None
_ocr_processor = None

# Upload storage
_uploads = {}


def get_chatbot():
    """Get chatbot instance."""
    global _chatbot
    if _chatbot is None:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    return _chatbot


def get_retriever():
    """Get retriever instance."""
    global _retriever
    if _retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized")
    return _retriever


def get_ocr_processor():
    """Get OCR processor instance."""
    global _ocr_processor
    return _ocr_processor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global _chatbot, _retriever, _embedder, _vector_store, _ocr_processor

    logger.info("Starting Iraqi Law Chatbot API...")

    try:
        # Initialize components
        from src.embeddings.embedder import Embedder
        from src.retrieval.vector_store import VectorStore, VectorStoreConfig, InMemoryVectorStore
        from src.retrieval.retriever import Retriever
        from src.chatbot.chatbot import Chatbot

        # Initialize embedder
        logger.info("Loading embedding model...")
        _embedder = Embedder(
            model_name=settings.embedding_model,
            device=None,
        )

        # Initialize vector store
        logger.info("Connecting to vector store...")
        try:
            config = VectorStoreConfig(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection_name=settings.qdrant_collection,
                embedding_dimension=settings.embedding_dimension,
            )
            _vector_store = VectorStore(config)
        except Exception as e:
            logger.warning(f"Qdrant not available, using in-memory store: {e}")
            _vector_store = InMemoryVectorStore(
                embedding_dimension=settings.embedding_dimension
            )

        # Initialize retriever
        _retriever = Retriever(
            embedder=_embedder,
            vector_store=_vector_store,
            use_hybrid=True,
        )

        # Initialize Claude LLM if API key is available
        llm_generate_func = None
        if ANTHROPIC_API_KEY:
            try:
                from src.llm.claude_llm import ClaudeLLM
                claude_llm = ClaudeLLM(api_key=ANTHROPIC_API_KEY)
                llm_generate_func = claude_llm.generate
                logger.info("Claude LLM initialized successfully")
            except Exception as e:
                logger.warning(f"Could not initialize Claude LLM: {e}")

        # Initialize chatbot
        _chatbot = Chatbot(
            retriever=_retriever,
            llm_generate=llm_generate_func,
        )

        # Initialize OCR processor (optional)
        try:
            from src.ocr.ocr_processor import OCRProcessor
            _ocr_processor = OCRProcessor(languages=["ar", "en"], gpu=False)
            logger.info("OCR processor initialized")
        except Exception as e:
            logger.warning(f"OCR not available: {e}")
            _ocr_processor = None

        logger.info("API initialized successfully")

    except Exception as e:
        logger.error(f"Failed to initialize API: {e}")
        raise

    yield

    # Cleanup
    logger.info("Shutting down API...")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Iraqi Law AI Chatbot",
        description="AI-powered chatbot for Iraqi legal documents with document analysis",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    return app


app = create_app()


@app.get("/", tags=["General"])
async def root():
    """Root endpoint."""
    return {
        "name": "Iraqi Law AI Chatbot",
        "version": "2.0.0",
        "features": ["chat", "search", "upload", "analyze"],
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Check API health status."""
    retriever = get_retriever()
    return HealthResponse(
        status="healthy",
        version="2.0.0",
        document_count=retriever.get_document_count(),
    )


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """Send a chat message and get a response."""
    chatbot = get_chatbot()

    try:
        if request.stream:
            async def generate():
                async for token in chatbot.chat_stream(
                    query=request.query,
                    filters=request.filters,
                ):
                    yield f"data: {json.dumps({'token': token})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(generate(), media_type="text/event-stream")

        response = chatbot.chat(
            query=request.query,
            filters=request.filters,
        )

        return ChatResponse(
            message=response.message,
            sources=response.sources,
            confidence=response.confidence,
            language=response.language,
        )

    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=SearchResponse, tags=["Search"])
async def search(request: SearchRequest):
    """Search for relevant legal documents."""
    retriever = get_retriever()

    try:
        results = retriever.search(
            query=request.query,
            top_k=request.top_k,
            filters=request.filters,
        )

        return SearchResponse(
            results=[
                SearchResult(
                    chunk_id=r.chunk_id,
                    text=r.text,
                    score=r.score,
                    document_name=r.document_name,
                    document_number=r.document_number,
                    article_number=r.article_number,
                    page_numbers=r.page_numbers,
                )
                for r in results
            ],
            total=len(results),
            query=request.query,
        )

    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload", response_model=UploadResponse, tags=["Upload"])
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF document for analysis.

    Supports:
    - Text-based PDFs (direct extraction)
    - Scanned PDFs (OCR extraction)
    - Arabic and English documents
    """
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    upload_id = str(uuid.uuid4())[:8]

    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # Extract text from PDF
        extracted_text = ""
        page_count = 0
        used_ocr = False

        try:
            import pdfplumber

            with pdfplumber.open(tmp_path) as pdf:
                page_count = len(pdf.pages)
                texts = []

                for page in pdf.pages:
                    text = page.extract_text() or ""
                    texts.append(text)

                extracted_text = "\n\n".join(texts)

            # Fix Arabic text (reverse words)
            from src.ingestion.pdf_processor import fix_arabic_text
            extracted_text = fix_arabic_text(extracted_text)

            # Check if we got enough text, otherwise try OCR
            if len(extracted_text.strip()) < 100 and _ocr_processor:
                logger.info("Text extraction sparse, trying OCR...")
                ocr_results = _ocr_processor.process_pdf(tmp_path)
                ocr_texts = [r.text for r in ocr_results]
                extracted_text = "\n\n".join(ocr_texts)
                used_ocr = True

        except Exception as e:
            logger.error(f"PDF extraction error: {e}")
            # Try OCR as fallback
            if _ocr_processor:
                ocr_results = _ocr_processor.process_pdf(tmp_path)
                ocr_texts = [r.text for r in ocr_results]
                extracted_text = "\n\n".join(ocr_texts)
                used_ocr = True
                page_count = len(ocr_results)
            else:
                raise HTTPException(status_code=500, detail=f"Failed to extract text: {e}")

        # Clean up temp file
        os.unlink(tmp_path)

        # Store upload info
        _uploads[upload_id] = {
            "filename": file.filename,
            "text": extracted_text,
            "page_count": page_count,
            "used_ocr": used_ocr,
        }

        return UploadResponse(
            upload_id=upload_id,
            filename=file.filename,
            status="success",
            extracted_text=extracted_text[:2000] + "..." if len(extracted_text) > 2000 else extracted_text,
            page_count=page_count,
            used_ocr=used_ocr,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze", response_model=AnalyzeResponse, tags=["Analyze"])
async def analyze_document(request: AnalyzeRequest):
    """Analyze a document and find related Iraqi laws.

    This endpoint:
    1. Extracts key topics from the document
    2. Searches for related Iraqi laws
    3. Provides a summary and legal notes
    """
    retriever = get_retriever()

    try:
        text = request.text

        # Detect document type based on keywords
        doc_type = "وثيقة عامة"  # Default: General document
        type_keywords = {
            "عقد": "عقد",  # Contract
            "اتفاقية": "اتفاقية",  # Agreement
            "وكالة": "وكالة",  # Power of Attorney
            "إيجار": "عقد إيجار",  # Lease
            "بيع": "عقد بيع",  # Sale contract
            "زواج": "عقد زواج",  # Marriage contract
            "عمل": "عقد عمل",  # Employment contract
            "شركة": "عقد شركة",  # Partnership
            "قرض": "عقد قرض",  # Loan
            "رهن": "عقد رهن",  # Mortgage
        }

        for keyword, dtype in type_keywords.items():
            if keyword in text:
                doc_type = dtype
                break

        # Extract key topics (simple keyword extraction)
        topic_keywords = [
            "حقوق", "التزامات", "ضمان", "تعويض", "فسخ", "إنهاء",
            "دفع", "مبلغ", "مدة", "شروط", "طرف", "موقع",
            "ملكية", "نقل", "تسليم", "استلام", "شهود",
        ]
        key_topics = [kw for kw in topic_keywords if kw in text][:5]

        if not key_topics:
            key_topics = ["وثيقة قانونية"]

        # Search for related laws using the document text
        # Use multiple search queries for better coverage
        search_queries = [
            text[:500],  # First part of document
            doc_type,  # Document type
            " ".join(key_topics),  # Key topics
        ]

        all_results = []
        seen_ids = set()

        for query in search_queries:
            if query.strip():
                results = retriever.search(query=query, top_k=request.top_k)
                for r in results:
                    if r.chunk_id not in seen_ids:
                        seen_ids.add(r.chunk_id)
                        all_results.append(r)

        # Sort by score and take top results
        all_results.sort(key=lambda x: x.score, reverse=True)
        top_results = all_results[:request.top_k]

        # Build related laws list
        related_laws = [
            RelatedLaw(
                document_name=r.document_name,
                article_number=r.article_number,
                text=r.text[:500] + "..." if len(r.text) > 500 else r.text,
                relevance_score=r.score,
            )
            for r in top_results
        ]

        # Generate summary
        summary_parts = [
            f"نوع الوثيقة: {doc_type}",
            f"عدد الكلمات: {len(text.split())}",
            f"المواضيع الرئيسية: {', '.join(key_topics)}",
            f"القوانين ذات الصلة: {len(related_laws)} قانون",
        ]
        summary = " | ".join(summary_parts)

        # Generate legal notes based on document type
        legal_notes = []

        if doc_type == "عقد":
            legal_notes = [
                "يجب التأكد من أهلية الأطراف المتعاقدة",
                "ينصح بتوثيق العقد لدى كاتب العدل",
                "راجع قانون الإثبات العراقي للمتطلبات",
            ]
        elif doc_type == "عقد إيجار":
            legal_notes = [
                "راجع قانون إيجار العقار رقم 87 لسنة 1979",
                "تأكد من تحديد مدة الإيجار بوضوح",
                "يجب تسجيل العقد إذا زادت المدة عن سنة",
            ]
        elif doc_type == "عقد عمل":
            legal_notes = [
                "راجع قانون العمل العراقي رقم 37 لسنة 2015",
                "تأكد من تضمين الحقوق الأساسية للعامل",
                "يجب تحديد الأجر وساعات العمل بوضوح",
            ]
        elif doc_type == "عقد زواج":
            legal_notes = [
                "راجع قانون الأحوال الشخصية رقم 188 لسنة 1959",
                "يجب توثيق العقد لدى المحكمة الشرعية",
                "تأكد من استيفاء شروط الزواج القانونية",
            ]
        else:
            legal_notes = [
                "يُنصح بمراجعة محامٍ متخصص",
                "تأكد من توافق الوثيقة مع القانون العراقي",
                "احتفظ بنسخة موثقة من الوثيقة",
            ]

        return AnalyzeResponse(
            summary=summary,
            document_type=doc_type,
            key_topics=key_topics,
            related_laws=related_laws,
            legal_notes=legal_notes,
        )

    except Exception as e:
        logger.error(f"Analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/upload/{upload_id}", tags=["Upload"])
async def get_upload(upload_id: str):
    """Get uploaded document details."""
    if upload_id not in _uploads:
        raise HTTPException(status_code=404, detail="Upload not found")

    return _uploads[upload_id]


@app.post("/ingest", response_model=IngestResponse, tags=["Admin"])
async def ingest_documents(
    request: IngestRequest,
    background_tasks: BackgroundTasks,
):
    """Ingest PDF documents into the system."""
    source_path = Path(request.source_dir)
    if not source_path.exists():
        raise HTTPException(
            status_code=400,
            detail=f"Source directory not found: {request.source_dir}"
        )

    async def run_ingestion():
        try:
            from src.ingestion.pdf_processor import PDFProcessor
            from src.ingestion.chunker import LegalChunker

            processor = PDFProcessor(source_path)
            chunker = LegalChunker(
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )

            documents = processor.process_directory()
            all_chunks = []

            for doc in documents:
                chunks = chunker.chunk_document(doc)
                all_chunks.extend(chunks)

            embeddings = _embedder.embed_chunks(all_chunks)
            _vector_store.add_embeddings(embeddings)

            logger.info(f"Ingested {len(documents)} documents, {len(all_chunks)} chunks")

        except Exception as e:
            logger.error(f"Ingestion error: {e}")

    background_tasks.add_task(run_ingestion)

    return IngestResponse(
        status="processing",
        documents_processed=0,
        chunks_created=0,
        errors=[],
    )


@app.get("/documents", tags=["Documents"])
async def list_documents():
    """List indexed documents."""
    retriever = get_retriever()
    return {
        "total": retriever.get_document_count(),
        "collection": settings.qdrant_collection,
    }


@app.delete("/documents", tags=["Admin"])
async def clear_documents():
    """Clear all documents from the index."""
    global _vector_store

    try:
        if hasattr(_vector_store, 'delete_collection'):
            _vector_store.delete_collection()
            _vector_store._ensure_collection()
        else:
            _vector_store.embeddings = []
            _vector_store.payloads = []

        return {"status": "cleared"}

    except Exception as e:
        logger.error(f"Clear error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history", tags=["Chat"])
async def get_chat_history():
    """Get conversation history."""
    chatbot = get_chatbot()
    return {
        "messages": [
            {
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp,
            }
            for msg in chatbot.get_history()
        ]
    }


@app.delete("/history", tags=["Chat"])
async def clear_chat_history():
    """Clear conversation history."""
    chatbot = get_chatbot()
    chatbot.clear_history()
    return {"status": "cleared"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )
