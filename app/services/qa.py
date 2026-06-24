from __future__ import annotations

from app.core.config import Settings
from app.domain.models import AnswerResult
from app.pipelines.indexing import INDEX
from app.services.llm import LLMClient


def _fallback_answer(question: str, contexts: list[str]) -> str:
    if not contexts:
        return "I could not find relevant dataset evidence for that question."

    evidence_lines = []
    for idx, context in enumerate(contexts, start=1):
        first_lines = [line for line in context.splitlines() if line.strip()][:5]
        evidence_lines.append(f"{idx}. " + " | ".join(first_lines))

    return (
        f"Based on the retrieved dataset evidence for: {question}\n\n"
        "Key evidence:\n"
        + "\n".join(evidence_lines)
        + "\n\nUse these findings to decide the next preprocessing or modeling step."
    )


async def answer_question(dataset_id: str, question: str, settings: Settings) -> AnswerResult:
    evidence = INDEX.retrieve(question=question, dataset_id=dataset_id, top_k=settings.top_k)
    contexts = [item.content for item in evidence]
    prompt = (
        "Use only the provided context.\n\n"
        f"Context:\n{chr(10).join(contexts)}\n\n"
        f"Question:\n{question}\n\n"
        "Answer with evidence:"
    )

    llm_answer = await LLMClient(settings).generate(prompt)
    return AnswerResult(answer=llm_answer or _fallback_answer(question, contexts), evidence=evidence)
