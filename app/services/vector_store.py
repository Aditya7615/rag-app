from typing import Any

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger("vector_store")


class VectorStoreService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.pc = Pinecone(api_key=self.settings.pinecone_api_key)
        self._ensure_index_exists()
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.settings.hf_embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vector_store = PineconeVectorStore(
            index=self.pc.Index(self.settings.pinecone_index_name),
            embedding=self.embeddings,
            namespace=self.settings.pinecone_namespace,
            text_key="content",
        )

    def _ensure_index_exists(self) -> None:
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        if self.settings.pinecone_index_name not in existing_indexes:
            logger.info(f"Creating Pinecone index: {self.settings.pinecone_index_name}")
            self.pc.create_index(
                name=self.settings.pinecone_index_name,
                dimension=self.settings.hf_embedding_dimension,
                metric=self.settings.pinecone_metric,
                spec=ServerlessSpec(
                    cloud=self.settings.pinecone_cloud,
                    region=self.settings.pinecone_region,
                ),
            )
        else:
            logger.info(f"Using existing Pinecone index: {self.settings.pinecone_index_name}")

    def add_documents(self, documents: list[Document]) -> list[str]:
        if not documents:
            return []
        ids = [
            f"{doc.metadata.get('document_id', 'unknown')}_{doc.metadata.get('chunk_index', i)}"
            for i, doc in enumerate(documents)
        ]
        self.vector_store.add_documents(documents, ids=ids)
        logger.info(f"Added {len(documents)} documents to vector store")
        return ids

    def similarity_search(
        self,
        query: str,
        k: int = 10,
        filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        return self.vector_store.similarity_search(query, k=k, filter=filter)  # type: ignore[return-value]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 10,
        filter: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        return self.vector_store.similarity_search_with_score(query, k=k, filter=filter)  # type: ignore[return-value]

    def hybrid_search(
        self,
        query: str,
        k: int = 10,
        alpha: float = 0.5,
        filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        dense_results = self.similarity_search_with_score(query, k=k * 2, filter=filter)
        sparse_results = self._sparse_search(query, k=k * 2, filter=filter)
        combined = self._merge_results(dense_results, sparse_results, alpha, k)
        return combined

    def _sparse_search(
        self,
        query: str,
        k: int,
        filter: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        index = self.pc.Index(self.settings.pinecone_index_name)
        sparse_vector = self._create_sparse_vector(query)
        results = index.query(
            namespace=self.settings.pinecone_namespace,
            sparse_vector=sparse_vector,
            top_k=k,
            include_metadata=True,
            filter=filter,
        )
        docs_with_scores = []
        for match in results.matches:
            doc = Document(
                page_content=match.metadata.get("content", ""),
                metadata={k: v for k, v in match.metadata.items() if k != "content"},
            )
            docs_with_scores.append((doc, match.score))
        return docs_with_scores

    def _create_sparse_vector(self, text: str) -> dict[str, list[Any]]:
        words = text.lower().split()
        indices = []
        values = []
        for i, word in enumerate(words[:1000]):
            indices.append(hash(word) % 10000)
            values.append(1.0)
        return {"indices": indices, "values": values}

    def _merge_results(
        self,
        dense_results: list[tuple[Document, float]],
        sparse_results: list[tuple[Document, float]],
        alpha: float,
        k: int,
    ) -> list[Document]:
        scored_docs: dict[str, float] = {}
        for doc, score in dense_results:
            key = f"{doc.metadata.get('document_id')}_{doc.metadata.get('chunk_index')}"
            scored_docs[key] = scored_docs.get(key, 0) + alpha * score
        for doc, score in sparse_results:
            key = f"{doc.metadata.get('document_id')}_{doc.metadata.get('chunk_index')}"
            scored_docs[key] = scored_docs.get(key, 0) + (1 - alpha) * score
        sorted_docs = sorted(scored_docs.items(), key=lambda x: x[1], reverse=True)[:k]
        result_docs = []
        for key, _ in sorted_docs:
            for doc, _ in dense_results + sparse_results:
                doc_key = f"{doc.metadata.get('document_id')}_{doc.metadata.get('chunk_index')}"
                if doc_key == key:
                    result_docs.append(doc)
                    break
        return result_docs

    def delete_documents(self, document_ids: list[str]) -> None:
        index = self.pc.Index(self.settings.pinecone_index_name)
        index.delete(ids=document_ids, namespace=self.settings.pinecone_namespace)
        logger.info(f"Deleted {len(document_ids)} documents from vector store")

    def get_index_stats(self) -> dict[str, Any]:
        index = self.pc.Index(self.settings.pinecone_index_name)
        return index.describe_index_stats()  # type: ignore[return-value]

    def list_documents(self) -> list[dict[str, Any]]:
        index = self.pc.Index(self.settings.pinecone_index_name)
        stats = index.describe_index_stats()
        namespaces = stats.get("namespaces", {})
        namespace_stats = namespaces.get(self.settings.pinecone_namespace, {})
        
        if namespace_stats.get("vector_count", 0) == 0:
            return []
        
        results = index.query(
            namespace=self.settings.pinecone_namespace,
            vector=[0] * self.settings.hf_embedding_dimension,
            top_k=10000,
            include_metadata=True,
        )
        
        doc_map = {}
        for match in results.matches:
            meta = match.metadata
            doc_id = meta.get("document_id", "unknown")
            if doc_id not in doc_map:
                doc_map[doc_id] = {
                    "document_id": doc_id,
                    "title": meta.get("title", "Unknown"),
                    "source": meta.get("source", "unknown"),
                    "chunks": 0,
                    "created_at": meta.get("created_at", ""),
                }
            doc_map[doc_id]["chunks"] += 1
        
        return list(doc_map.values())