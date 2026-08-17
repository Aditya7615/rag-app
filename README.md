# RAG Document Assistant

A production-ready Retrieval-Augmented Generation (RAG) application with hybrid search, reranking, document management, and evaluation capabilities.

## Features

- **Document Ingestion**: Upload PDFs, text files, URLs, or paste text directly
- **Vector Search**: Semantic search using Pinecone with HuggingFace embeddings
- **Hybrid Search**: Combine dense + sparse retrieval (optional)
- **Reranking**: Cohere reranker for improved relevance
- **LLM Generation**: Google Gemini for answer generation with citations
- **Document Management**: List, view, and delete uploaded documents
- **Evaluation**: RAGAS-based pipeline evaluation
- **Web UI**: Streamlit frontend for easy interaction

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Streamlit  │────▶│   FastAPI   │────▶│  Pinecone   │
│   Frontend  │     │    Backend  │     │  Vector DB  │
└─────────────┘     └─────────────┘     └─────────────┘
                           │
                    ┌──────┴──────┐
                    │  Services   │
                    │ • Ingestion │
                    │ • Search    │
                    │ • Rerank    │
                    │ • Generate  │
                    └─────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- Pinecone account & API key
- Google AI Studio API key (Gemini)
- Cohere API key (optional, for reranking)

### Installation

```bash
# Clone and enter directory
cd rag-app

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Copy environment template and configure
cp .env.example .env
# Edit .env with your API keys
```

### Configuration

Edit `.env` with your credentials:

```env
GOOGLE_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=rag-app-index
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
COHERE_API_KEY=your_cohere_api_key  # Optional
LANGSMITH_API_KEY=your_langsmith_key  # Optional
```

### Running the Application

**Terminal 1 - Start API Server:**
```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 - Start Streamlit UI:**
```bash
streamlit run streamlit_app.py --server.port 8502
```

Open http://localhost:8502 in your browser.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/health` | Health check |
| POST | `/api/v1/ingest/file` | Upload document (multipart) |
| POST | `/api/v1/ingest` | Ingest text/URL (JSON) |
| POST | `/api/v1/query` | Ask question (RAG) |
| POST | `/api/v1/search` | Semantic search only |
| POST | `/api/v1/generate` | Generate with custom params |
| GET | `/api/v1/documents` | List all documents |
| DELETE | `/api/v1/documents/{id}` | Delete document |
| GET | `/api/v1/stats` | Vector store statistics |
| POST | `/api/v1/evaluate` | Run RAGAS evaluation |

### Example API Usage

**Upload a file:**
```bash
curl -X POST http://localhost:8000/api/v1/ingest/file \
  -F "file=@document.pdf"
```

**Ask a question:**
```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "top_k": 5}'
```

## Project Structure

```
rag-app/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app factory
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py        # Settings management
│   │   └── logging.py       # Loguru configuration
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py        # API endpoints
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py       # Pydantic models
│   └── services/
│       ├── __init__.py
│       ├── ingestion.py     # Document processing
│       ├── vector_store.py  # Pinecone operations
│       ├── reranker.py      # Cohere reranking
│       ├── generator.py     # LLM generation
│       ├── rag_pipeline.py  # Main pipeline
│       └── evaluation.py    # RAGAS evaluation
├── streamlit_app.py         # Streamlit frontend
├── tests/                   # Pytest suite
├── .env.example            # Environment template
├── requirements.txt        # Python dependencies
├── pyproject.toml          # Project metadata
├── Dockerfile              # Container build
├── docker-compose.yml      # Multi-container setup
└── README.md               # This file
```

## Configuration Options

Key settings in `.env` or `app/core/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `chunk_size` | 400 | Text chunk size for embedding |
| `chunk_overlap` | 50 | Overlap between chunks |
| `top_k` | 10 | Documents to retrieve |
| `rerank_top_k` | 5 | Documents after reranking |
| `max_tokens` | 500 | LLM response limit |
| `hf_embedding_model` | all-MiniLM-L6-v2 | Embedding model |
| `gemini_chat_model` | gemini-flash-latest | LLM model |

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Lint
ruff check app/

# Type check
mypy app/

# Format
ruff format app/
```

## Docker Deployment

```bash
# Build and run
docker-compose up --build

# Or build manually
docker build -t rag-app .
docker run -p 8000:8000 --env-file .env rag-app
```

## Performance Tips

1. **Reduce latency**: Lower `top_k`, disable `use_hybrid`, reduce `max_tokens`
2. **Better accuracy**: Enable `use_hybrid`, increase `top_k`, use reranking
3. **Cost optimization**: Use smaller embedding model, reduce chunk size
4. **Batch ingestion**: Process multiple documents in one request

## License

MIT License - feel free to use for any project.