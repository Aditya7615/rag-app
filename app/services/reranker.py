
import cohere
from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger("reranker")


class RerankerService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = None
        if self.settings.cohere_api_key:
            self.client = cohere.ClientV2(api_key=self.settings.cohere_api_key)

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int | None = None,
    ) -> list[Document]:
        if not self.client or not documents:
            return documents[:top_k] if top_k else documents

        top_k = top_k or self.settings.rerank_top_k
        texts = [doc.page_content for doc in documents]

        try:
            response = self.client.rerank(
                model=self.settings.cohere_rerank_model,
                query=query,
                documents=texts,
                top_n=min(top_k, len(documents)),
                return_documents=True,
            )

            reranked = []
            for result in response.results:
                original_doc = documents[result.index]
                original_doc.metadata["rerank_score"] = result.relevance_score
                reranked.append(original_doc)

            logger.info(f"Reranked {len(documents)} documents to top {len(reranked)}")
            return reranked
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return documents[:top_k]
