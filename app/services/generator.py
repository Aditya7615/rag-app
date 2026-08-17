from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger("generator")


class GenerationService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.llm = ChatGoogleGenerativeAI(
            model=self.settings.gemini_chat_model,
            google_api_key=self.settings.google_api_key,
            temperature=0.1,
            convert_system_message_to_human=True,
        )
        self.system_prompt = (
            "You are a helpful AI assistant that answers questions "
            "based on the provided context.\n"
            "Follow these rules:\n"
            "1. Only use information from the provided context to answer\n"
            "2. If the context doesn't contain enough information, say so\n"
            "3. Be concise and accurate\n"
            "4. Cite sources using [doc_id:chunk_index] format\n"
            "5. Don't make up information"
        )

    def generate(
        self,
        query: str,
        context_docs: list[Document],
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1000,
    ) -> dict[str, Any]:
        if not context_docs:
            return {
                "answer": "I don't have enough information to answer this question.",
                "sources": [],
                "tokens_used": {"prompt": 0, "completion": 0, "total": 0},
            }

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt or self.system_prompt),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ])

        context_text = self._format_context(context_docs)

        chain = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        try:
            answer = chain.invoke({"context": context_text, "question": query})
            tokens = self._estimate_tokens(context_text, query, answer)
            sources = self._extract_sources(context_docs)

            logger.info(f"Generated answer for query: {query[:50]}...")
            return {
                "answer": answer,
                "sources": sources,
                "tokens_used": tokens,
            }
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return {
                "answer": f"Error generating answer: {str(e)}",
                "sources": [],
                "tokens_used": {"prompt": 0, "completion": 0, "total": 0},
            }

    def _format_context(self, docs: list[Document]) -> str:
        parts = []
        for doc in docs[:5]:  # Limit context to top 5 docs
            doc_id = doc.metadata.get("document_id", "unknown")
            chunk_idx = doc.metadata.get("chunk_index", 0)
            source = f"[{doc_id}:{chunk_idx}]"
            content = doc.page_content[:500]  # Truncate long content
            parts.append(f"{source} {content}")
        return "\n\n".join(parts)

    def _extract_sources(self, docs: list[Document]) -> list[dict[str, Any]]:
        sources = []
        for doc in docs:
            content = doc.page_content
            if len(content) > 200:
                content = content[:200] + "..."
            sources.append({
                "content": content,
                "metadata": doc.metadata,
                "score": doc.metadata.get("rerank_score", doc.metadata.get("score", 0.0)),
                "document_id": doc.metadata.get("document_id", "unknown"),
                "chunk_index": doc.metadata.get("chunk_index", 0),
            })
        return sources

    def _estimate_tokens(self, context: str, query: str, answer: str) -> dict[str, int]:
        prompt_tokens = len(context.split()) + len(query.split())
        completion_tokens = len(answer.split())
        return {
            "prompt": int(prompt_tokens * 1.3),
            "completion": int(completion_tokens * 1.3),
            "total": int((prompt_tokens + completion_tokens) * 1.3),
        }