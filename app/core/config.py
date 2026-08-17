from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    app_name: str = "rag-app"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Google Gemini
    google_api_key: str = Field(default="", validation_alias="GOOGLE_API_KEY")
    gemini_chat_model: str = "gemini-flash-latest"
    gemini_embedding_model: str = "models/embedding-001"

    # HuggingFace Embeddings (local)
    hf_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    hf_embedding_dimension: int = 384

    # Pinecone
    pinecone_api_key: str = Field(default="", validation_alias="PINECONE_API_KEY")
    pinecone_index_name: str = "rag-app-index"
    pinecone_namespace: str = "default"
    pinecone_metric: str = "cosine"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # Cohere (reranking)
    cohere_api_key: Optional[str] = Field(default=None, validation_alias="COHERE_API_KEY")
    cohere_rerank_model: str = "rerank-english-v3.0"

    # LangSmith
    langsmith_api_key: Optional[str] = Field(default=None, validation_alias="LANGSMITH_API_KEY")
    langsmith_project: str = "rag-app"
    langsmith_tracing: bool = True

    # Document Processing
    chunk_size: int = 400
    chunk_overlap: int = 50
    max_chunks_per_doc: int = 50

    # Retrieval
    top_k: int = 10
    rerank_top_k: int = 5
    hybrid_alpha: float = 0.5

    # Evaluation
    ragas_eval_model: str = "gemini-1.5-flash"


@lru_cache
def get_settings() -> Settings:
    return Settings()