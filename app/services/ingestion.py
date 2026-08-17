import hashlib
from pathlib import Path
from typing import Any

import httpx
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger("ingestion")


class DocumentIngestionService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _generate_doc_id(self, content: str, source: str) -> str:
        content_hash = hashlib.sha256(f"{source}:{content}".encode()).hexdigest()[:16]
        return f"doc_{content_hash}"

    def _create_chunks(self, text: str, doc_id: str, metadata: dict[str, Any]) -> list[Document]:
        chunks = self.text_splitter.split_text(text)
        documents = []
        for i, chunk in enumerate(chunks[:self.settings.max_chunks_per_doc]):
            chunk_metadata = {
                **metadata,
                "document_id": doc_id,
                "chunk_index": i,
                "total_chunks": len(chunks),
            }
            documents.append(Document(page_content=chunk, metadata=chunk_metadata))
        return documents

    async def ingest_text(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, list[Document]]:
        doc_id = self._generate_doc_id(content, "text")
        meta = metadata or {}
        title = meta.get("title", "Pasted Text")
        meta.update({"source": "text", "document_id": doc_id, "title": title})
        documents = self._create_chunks(content, doc_id, meta)
        logger.info(f"Ingested text document {doc_id} with {len(documents)} chunks")
        return doc_id, documents

    async def ingest_file(
        self,
        file_path: str,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, list[Document]]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if path.suffix.lower() == ".pdf":
            content = self._extract_pdf_text(file_path)
        elif path.suffix.lower() in [".md", ".txt", ".py", ".js", ".ts", ".json"]:
            content = path.read_text(encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        doc_id = self._generate_doc_id(content, str(path))
        meta = metadata or {}
        meta.update({
            "source": "file",
            "file_name": path.name,
            "title": path.stem,  # Use filename without extension as title
            "file_path": str(path),
            "document_id": doc_id,
        })
        documents = self._create_chunks(content, doc_id, meta)
        logger.info(f"Ingested file {path.name} as {doc_id} with {len(documents)} chunks")
        return doc_id, documents

    async def ingest_url(
        self,
        url: str,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, list[Document]]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(url)
            response.raise_for_status()
            content = response.text

        doc_id = self._generate_doc_id(content, url)
        meta = metadata or {}
        from urllib.parse import urlparse
        title = urlparse(url).netloc or url
        meta.update({"source": "url", "url": url, "document_id": doc_id, "title": title})
        documents = self._create_chunks(content, doc_id, meta)
        logger.info(f"Ingested URL {url} as {doc_id} with {len(documents)} chunks")
        return doc_id, documents

    def _extract_pdf_text(self, file_path: str) -> str:
        reader = PdfReader(file_path)
        texts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                texts.append(text)
        return "\n\n".join(texts)
