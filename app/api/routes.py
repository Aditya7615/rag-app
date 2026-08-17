import time
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import (
    EvaluationRequest,
    EvaluationResult,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    SearchRequest,
    SearchResponse,
)
from app.services.evaluation import EvaluationService
from app.services.rag_pipeline import RAGPipeline

logger = get_logger("api")
router = APIRouter()


def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


def get_evaluation_service() -> EvaluationService:
    return EvaluationService()


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    settings = get_settings()
    pipeline = get_pipeline()
    stats = pipeline.get_stats()
    vector_count = (
        stats.get("namespaces", {})
        .get(settings.pinecone_namespace, {})
        .get("vector_count", 0)
    )
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        services={
            "vector_store": "connected" if stats else "disconnected",
            "pinecone_index": str(vector_count),
        },
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    request: IngestRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IngestResponse:
    try:
        result = await pipeline.ingest(
            source=request.source.value,
            content=request.content,
            url=str(request.url) if request.url else None,
            file_path=request.file_path,
            metadata=request.metadata,
        )
        return IngestResponse(
            document_id=result["document_id"],
            chunks_created=result["chunks_created"],
            status=result["status"],
        )
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    metadata: str = Form("{}"),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IngestResponse:
    import json
    import os
    import tempfile

    try:
        meta = json.loads(metadata)
        with tempfile.NamedTemporaryFile(delete=False, suffix=file.filename) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        result = await pipeline.ingest(
            source="file",
            file_path=tmp_path,
            metadata=meta,
        )

        os.unlink(tmp_path)
        return IngestResponse(
            document_id=result["document_id"],
            chunks_created=result["chunks_created"],
            status=result["status"],
        )
    except Exception as e:
        logger.error(f"File ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search", response_model=SearchResponse)
async def search_documents(
    request: SearchRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> SearchResponse:
    try:
        start = time.time()
        result = pipeline.search(
            query=request.query,
            top_k=request.top_k or 20,
            use_hybrid=request.use_hybrid,
            use_rerank=request.use_rerank,
            filters=request.filters,
        )
        elapsed = (time.time() - start) * 1000

        return SearchResponse(
            query=result["query"],
            results=result["results"],
            total_results=result["total_results"],
            search_time_ms=elapsed,
        )
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query", response_model=GenerateResponse)
async def query_rag(
    request: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> GenerateResponse:
    gen_request = GenerateRequest(
        query=request.question,
        top_k=request.top_k,
        use_hybrid=request.use_hybrid,
        use_rerank=request.use_rerank,
    )
    return await generate_answer(gen_request, pipeline)


@router.post("/generate", response_model=GenerateResponse)
async def generate_answer(
    request: GenerateRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> GenerateResponse:
    try:
        result = pipeline.generate(
            query=request.query,
            top_k=request.top_k or 20,
            use_hybrid=request.use_hybrid,
            use_rerank=request.use_rerank,
            filters=request.filters,
            system_prompt=request.system_prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        return GenerateResponse(
            query=result["query"],
            answer=result["answer"],
            sources=result["sources"],
            tokens_used=result["tokens_used"],
            generation_time_ms=result["generation_time_ms"],
        )
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/evaluate", response_model=EvaluationResult)
async def evaluate_rag(
    request: EvaluationRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
    eval_service: EvaluationService = Depends(get_evaluation_service),
) -> EvaluationResult:
    try:
        result = eval_service.evaluate_pipeline(pipeline, request.questions, request.ground_truths)
        return EvaluationResult(**result)
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> dict[str, Any]:
    try:
        pipeline.delete_document(document_id)
        return {"status": "deleted", "document_id": document_id}
    except Exception as e:
        logger.error(f"Deletion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats")
async def get_stats(pipeline: RAGPipeline = Depends(get_pipeline)) -> dict[str, Any]:
    return pipeline.get_stats()


@router.get("/documents")
async def list_documents(pipeline: RAGPipeline = Depends(get_pipeline)) -> list[dict[str, Any]]:
    return pipeline.list_documents()
