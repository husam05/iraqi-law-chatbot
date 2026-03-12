# Iraqi Law AI Chatbot

AI-powered chatbot for querying Iraqi legal documents from the Official Gazette (الوقائع العراقية).

## Features

- **Arabic NLP**: Optimized for Modern Standard Arabic with support for Kurdish and English
- **RAG-based Q&A**: Retrieval-Augmented Generation for accurate legal answers
- **Hybrid Search**: Combines semantic (vector) and keyword (BM25) search
- **Legal Structure Awareness**: Intelligent chunking by articles, clauses, and sections
- **Multi-language Support**: Arabic, Kurdish, and English interfaces
- **Source Citations**: Always shows source documents for transparency

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      USER INTERFACE                              │
│  (Streamlit Chat / FastAPI / Mobile App)                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    CHATBOT ENGINE                                │
│  - Query understanding (Arabic NLP)                             │
│  - Intent classification                                        │
│  - Response generation (RAG-based)                              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│               RETRIEVAL SYSTEM (RAG)                            │
│  - Vector embeddings (multilingual-e5-large)                    │
│  - Semantic search + BM25 keyword search                        │
│  - Re-ranking for relevance                                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                  VECTOR DATABASE (Qdrant)                        │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose (for containerized deployment)
- 8GB+ RAM (for embedding model)
- GPU recommended (for faster inference)

### Installation

1. **Clone and setup:**
```bash
cd iraqi-law-chatbot
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. **Configure environment:**
```bash
cp .env.example .env
# Edit .env with your settings
```

3. **Ingest documents:**
```bash
python scripts/ingest_documents.py --source "/path/to/القوانين العراقية/القوانين العراقية"
```

4. **Start the API:**
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

5. **Start the frontend:**
```bash
streamlit run frontend/app.py
```

### Docker Deployment

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

Services will be available at:
- **API**: http://localhost:8000
- **Frontend**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs
- **Qdrant UI**: http://localhost:6333/dashboard

## Project Structure

```
iraqi-law-chatbot/
├── src/
│   ├── ingestion/       # PDF extraction, chunking
│   │   ├── pdf_processor.py
│   │   └── chunker.py
│   ├── embeddings/      # Vector generation
│   │   └── embedder.py
│   ├── retrieval/       # RAG pipeline
│   │   ├── retriever.py
│   │   └── vector_store.py
│   ├── chatbot/         # Query handling
│   │   └── chatbot.py
│   ├── ocr/             # Scanned document OCR
│   │   └── ocr_processor.py
│   └── api/             # FastAPI endpoints
│       └── main.py
├── frontend/            # Streamlit app
│   └── app.py
├── scripts/             # Utility scripts
│   └── ingest_documents.py
├── tests/               # Unit tests
├── data/
│   ├── raw/             # Original PDFs
│   ├── processed/       # Extracted text, metadata
│   └── vectors/         # Qdrant data
├── models/              # Downloaded LLM weights
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/chat` | POST | Send a question, get AI response with sources |
| `/search` | POST | Search documents without AI response |
| `/health` | GET | Check system health |
| `/documents` | GET | List indexed documents |
| `/ingest` | POST | Trigger document ingestion |
| `/history` | GET/DELETE | Manage conversation history |

### Example Chat Request

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"query": "ما هي شروط قانون ذوي الاحتياجات الخاصة؟"}'
```

Response:
```json
{
  "message": "وفقاً لقانون رعاية ذوي الإعاقة والاحتياجات الخاصة...",
  "sources": [
    {
      "document_name": "4778.pdf",
      "article_number": "3",
      "page_numbers": [2],
      "relevance_score": 0.92
    }
  ],
  "confidence": 0.87,
  "language": "ar"
}
```

## Configuration

Key settings in `.env`:

| Variable | Description | Default |
|----------|-------------|---------|
| `EMBEDDING_MODEL` | Hugging Face model for embeddings | `intfloat/multilingual-e5-large` |
| `QDRANT_HOST` | Qdrant server host | `localhost` |
| `QDRANT_PORT` | Qdrant server port | `6333` |
| `CHUNK_SIZE` | Target chunk size in characters | `1000` |
| `CHUNK_OVERLAP` | Overlap between chunks | `200` |

## Models

### Embedding Model
- **Default**: `intfloat/multilingual-e5-large` (1024 dimensions)
- **Alternatives**:
  - `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`
  - `Alibaba-NLP/gte-multilingual-base`

### LLM Options (for response generation)
- **Recommended**: Jais-30B (best Arabic), Llama-3-70B, Qwen2-72B
- **Cloud APIs**: Claude, GPT-4 (via API keys in `.env`)

## Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_retriever.py -v
```

## Document Processing

The system processes Iraqi Official Gazette PDFs:

1. **PDF Extraction**: Uses PyMuPDF for text-searchable PDFs
2. **Structure Detection**: Identifies articles (المادة), sections (الفصل), clauses
3. **Chunking**: Splits by legal structure boundaries with overlap
4. **Embedding**: Generates vectors using multilingual model
5. **Indexing**: Stores in Qdrant with metadata filters

### OCR for Scanned Documents

For scanned PDFs, enable OCR:
```bash
python scripts/ingest_documents.py --source /path/to/pdfs --enable-ocr
```

Uses EasyOCR with Arabic language support.

## Legal Disclaimer

⚠️ **Important**: This system is for reference purposes only. It is NOT a substitute for professional legal advice. Always consult a qualified lawyer for legal matters.

## License

[Specify your license]

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `pytest tests/`
5. Submit a pull request

## Support

For issues and questions, please open a GitHub issue.
