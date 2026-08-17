import time
from typing import Any

from langchain_core.documents import Document

from app.core.logging import get_logger
from app.services.generator import GenerationService
from app.services.ingestion import DocumentIngestionService
from app.services.reranker import RerankerService
from app.services.vector_store import VectorStoreService

logger = get_logger("rag_pipeline")


class RAGPipeline:
    def __init__(self) -> None:
        self.ingestion = DocumentIngestionService()
        self.vector_store = VectorStoreService()
        self.reranker = RerankerService()
        self.generator = GenerationService()

    async def ingest(
        self,
        source: str,
        content: str | None = None,
        url: str | None = None,
        file_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        start_time = time.time()

        if source == "text":
            doc_id, documents = await self.ingestion.ingest_text(content or "", metadata)
        elif source == "file":
            doc_id, documents = await self.ingestion.ingest_file(file_path or "", metadata)
        elif source == "url":
            doc_id, documents = await self.ingestion.ingest_url(url or "", metadata)
        else:
            raise ValueError(f"Unknown source type: {source}")

        self.vector_store.add_documents(documents)

        elapsed = (time.time() - start_time) * 1000
        logger.info(f"Ingestion completed in {elapsed:.2f}ms")

        return {
            "document_id": doc_id,
            "chunks_created": len(documents),
            "status": "success",
            "time_ms": elapsed,
        }

    def search(
        self,
        query: str,
        top_k: int = 10,
        use_hybrid: bool = False,
        use_rerank: bool = True,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        start_time = time.time()

        # Use simple similarity search by default (faster)
        documents = self.vector_store.similarity_search(query, k=top_k, filter=filters)

        if use_rerank and documents:
            documents = self.reranker.rerank(query, documents, top_k=min(top_k, 5))

        results = []
        for doc in documents[:top_k]:
            results.append({
                "content": doc.page_content,
                "score": doc.metadata.get("rerank_score", doc.metadata.get("score", 0.0)),
                "metadata": doc.metadata,
                "document_id": doc.metadata.get("document_id", "unknown"),
                "chunk_index": doc.metadata.get("chunk_index", 0),
            })

        elapsed = (time.time() - start_time) * 1000
        return {
            "query": query,
            "results": results,
            "total_results": len(results),
            "search_time_ms": elapsed,
        }

    def generate(
        self,
        query: str,
        top_k: int = 10,
        use_hybrid: bool = False,
        use_rerank: bool = True,
        filters: dict[str, Any] | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 500,
    ) -> dict[str, Any]:
        start_time = time.time()

        search_result = self.search(query, top_k, use_hybrid, use_rerank, filters)
        documents = [
            Document(page_content=r["content"], metadata=r["metadata"])
            for r in search_result["results"]
        ]

        generation_result = self.generator.generate(
            query, documents, system_prompt, temperature, max_tokens
        )

        elapsed = (time.time() - start_time) * 1000
        return {
            "query": query,
            "answer": generation_result["answer"],
            "sources": generation_result["sources"],
            "tokens_used": generation_result["tokens_used"],
            "generation_time_ms": elapsed,
            "search_time_ms": search_result["search_time_ms"],
        }

    def delete_document(self, document_id: str) -> None:
        self.vector_store.delete_documents([f"{document_id}_{i}" for i in range(1000)])

    def get_stats(self) -> dict[str, Any]:
        return self.vector_store.get_index_stats()  # type: ignore[return-value]

    def list_documents(self) -> list[dict[str, Any]]:
        return self.vector_store.list_documents()
