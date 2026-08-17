from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, HttpUrl


class DocumentSource(str, Enum):
    UPLOAD = "upload"
    URL = "url"
    TEXT = "text"


class IngestRequest(BaseModel):
    source: DocumentSource
    content: str | None = None
    url: HttpUrl | None = None
    file_path: str | None = None
    metadata: dict[str, Any] | None = None


class IngestResponse(BaseModel):
    document_id: str
    chunks_created: int
    status: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int | None = None
    use_hybrid: bool = False
    use_rerank: bool = True
    filters: dict[str, Any] | None = None


class SearchResult(BaseModel):
    content: str
    score: float
    metadata: dict[str, Any]
    document_id: str
    chunk_index: int


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    total_results: int
    search_time_ms: float


class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int | None = None
    use_hybrid: bool = False
    use_rerank: bool = True
    filters: dict[str, Any] | None = None
    system_prompt: str | None = None
    temperature: float = 0.1
    max_tokens: int = 1000


class GenerateResponse(BaseModel):
    query: str
    answer: str
    sources: list[SearchResult]
    tokens_used: dict[str, int]
    generation_time_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str
    services: dict[str, str]


class EvaluationRequest(BaseModel):
    questions: list[str]
    ground_truths: list[str] | None = None
    contexts: list[list[str]] | None = None


class EvaluationResult(BaseModel):
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    details: dict[str, Any]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = 5
    use_hybrid: bool = False
    use_rerank: bool = True
