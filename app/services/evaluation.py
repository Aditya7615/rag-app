from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.services.rag_pipeline import RAGPipeline

from datasets import Dataset
from langchain_google_genai import ChatGoogleGenerativeAI
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger("evaluation")


class EvaluationService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.eval_llm = ChatGoogleGenerativeAI(
            model=self.settings.ragas_eval_model,
            google_api_key=self.settings.google_api_key,
            temperature=0,
            convert_system_message_to_human=True,
        )

    def evaluate_rag(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        ground_truths: list[str] | None = None,
    ) -> dict[str, Any]:
        data = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
        }
        if ground_truths:
            data["ground_truth"] = ground_truths

        dataset = Dataset.from_dict(data)

        metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ]

        try:
            result = evaluate(
                dataset,
                metrics=metrics,
                llm=self.eval_llm,
            )

            scores = {metric.name: float(result[metric.name]) for metric in metrics}
            logger.info(f"Evaluation completed: {scores}")
            return {
                "faithfulness": scores.get("faithfulness", 0.0),
                "answer_relevancy": scores.get("answer_relevancy", 0.0),
                "context_precision": scores.get("context_precision", 0.0),
                "context_recall": scores.get("context_recall", 0.0),
                "details": scores,
            }
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            return {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_precision": 0.0,
                "context_recall": 0.0,
                "details": {"error": str(e)},
            }

    def evaluate_pipeline(
        self,
        pipeline: "RAGPipeline",
        questions: list[str],
        ground_truths: list[str] | None = None,
    ) -> dict[str, Any]:
        answers = []
        contexts = []

        for question in questions:
            result = pipeline.generate(question)
            answers.append(result["answer"])
            contexts.append([src["content"] for src in result["sources"]])

        return self.evaluate_rag(questions, answers, contexts, ground_truths)