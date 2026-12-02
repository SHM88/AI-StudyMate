"""Study features: Q&A, explain, summarize, MCQ generation, quiz scoring."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from modules.llm_client import LLMResponse, LLMUnavailableError, chat
from modules.retriever import DocumentRetriever, RetrievedChunk


GROUNDING_SYSTEM = (
    "You are AI StudyMate, a careful study assistant for university students. "
    "Answer ONLY using the provided document context. "
    "If the context does not contain enough information, say clearly that the "
    "information was not found in the uploaded document. Do not invent facts, "
    "formulas, or page numbers. Prefer simple, clear language."
)


@dataclass
class GroundedAnswer:
    answer: str
    source_pages: list[int]
    retrieved: list[RetrievedChunk]
    model: str | None = None
    not_found: bool = False


@dataclass
class MCQ:
    question: str
    options: list[str]  # exactly 4
    correct_index: int  # 0-3
    explanation: str = ""
    source_pages: list[int] = field(default_factory=list)


@dataclass
class QuizResult:
    total: int
    correct: int
    details: list[dict]

    @property
    def score_percent(self) -> float:
        if self.total == 0:
            return 0.0
        return 100.0 * self.correct / self.total


def _not_found_heuristic(text: str) -> bool:
    lowered = text.lower()
    markers = [
        "not found in the uploaded document",
        "not found in the document",
        "does not contain",
        "isn't in the document",
        "is not in the document",
        "no information",
        "cannot find",
        "can't find",
        "not mentioned",
    ]
    return any(m in lowered for m in markers)


def ask_question(
    question: str,
    retriever: DocumentRetriever,
    *,
    top_k: int | None = None,
) -> GroundedAnswer:
    retrieved = retriever.retrieve(question, top_k=top_k)
    pages = retriever.source_pages(retrieved)
    context = retriever.format_context(retrieved)

    if not context:
        return GroundedAnswer(
            answer=(
                "I could not find relevant passages in the uploaded document "
                "for that question. Try rephrasing, or upload a different PDF."
            ),
            source_pages=[],
            retrieved=[],
            not_found=True,
        )

    user_prompt = (
        f"Document context:\n{context}\n\n"
        f"Student question: {question}\n\n"
        "Instructions:\n"
        "- Base the answer only on the context above.\n"
        "- Mention source page numbers when helpful (e.g. 'According to page 3…').\n"
        "- If the answer is not in the context, say it was not found in the uploaded document."
    )
    response = chat(
        [
            {"role": "system", "content": GROUNDING_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]
    )
    return GroundedAnswer(
        answer=response.content,
        source_pages=pages,
        retrieved=retrieved,
        model=response.model,
        not_found=_not_found_heuristic(response.content),
    )


def explain_topic(
    topic: str,
    retriever: DocumentRetriever,
) -> GroundedAnswer:
    retrieved = retriever.retrieve(topic)
    pages = retriever.source_pages(retrieved)
    context = retriever.format_context(retrieved)

    if not context:
        return GroundedAnswer(
            answer="I could not find that topic in the uploaded document.",
            source_pages=[],
            retrieved=[],
            not_found=True,
        )

    user_prompt = (
        f"Document context:\n{context}\n\n"
        f"Topic to explain: {topic}\n\n"
        "Explain this topic in simpler language for a student. "
        "Use a short analogy or example when helpful. "
        "Stay faithful to the document; if the topic is missing, say so."
    )
    response = chat(
        [
            {"role": "system", "content": GROUNDING_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]
    )
    return GroundedAnswer(
        answer=response.content,
        source_pages=pages,
        retrieved=retrieved,
        model=response.model,
        not_found=_not_found_heuristic(response.content),
    )


def summarize_document(
    retriever: DocumentRetriever,
    focus: str | None = None,
) -> GroundedAnswer:
    # Prefer focused retrieval when the student names a chapter/section.
    query = focus.strip() if focus else "summary overview key points main concepts"
    retrieved = retriever.retrieve(query, top_k=min(8, max(4, len(retriever.chunks))))
    # If focus was empty, also blend in early chunks for coverage.
    if not focus:
        seen = {r.chunk.chunk_id for r in retrieved}
        for chunk in retriever.chunks[:4]:
            if chunk.chunk_id not in seen:
                from modules.retriever import RetrievedChunk as RC

                retrieved.append(RC(chunk=chunk, score=0.0))
                seen.add(chunk.chunk_id)

    pages = sorted({r.chunk.page_number for r in retrieved})
    context = retriever.format_context(retrieved)
    if not context:
        return GroundedAnswer(
            answer="There is no text available to summarize.",
            source_pages=[],
            retrieved=[],
            not_found=True,
        )

    focus_line = f"Focus on: {focus}\n" if focus else ""
    user_prompt = (
        f"Document context:\n{context}\n\n"
        f"{focus_line}"
        "Write a concise study summary with:\n"
        "1) A 2–3 sentence overview\n"
        "2) Bullet key points\n"
        "3) Important terms\n"
        "Use only the context. Do not invent content."
    )
    response = chat(
        [
            {"role": "system", "content": GROUNDING_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]
    )
    return GroundedAnswer(
        answer=response.content,
        source_pages=pages,
        retrieved=retrieved,
        model=response.model,
        not_found=_not_found_heuristic(response.content),
    )


def _extract_json_array(text: str) -> list:
    """Best-effort extraction of a JSON array from model output."""
    text = text.strip()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "questions" in data:
            return data["questions"]
    except json.JSONDecodeError:
        pass

    match = re.search(r"\[[\s\S]*\]", text)
    if match:
        data = json.loads(match.group(0))
        if isinstance(data, list):
            return data
    raise ValueError("Model did not return a valid JSON list of MCQs.")


def _normalize_mcq(raw: dict, source_pages: list[int]) -> MCQ | None:
    question = str(raw.get("question", "")).strip()
    options = raw.get("options") or raw.get("choices") or []
    if not question or not isinstance(options, list) or len(options) != 4:
        return None
    options = [str(o).strip() for o in options]

    correct = raw.get("correct_index", raw.get("answer_index", raw.get("correct")))
    correct_index: int | None = None
    if isinstance(correct, int) and 0 <= correct <= 3:
        correct_index = correct
    elif isinstance(correct, str):
        letter = correct.strip().upper()[:1]
        if letter in "ABCD":
            correct_index = "ABCD".index(letter)
        else:
            for i, opt in enumerate(options):
                if opt.lower() == correct.strip().lower():
                    correct_index = i
                    break
    if correct_index is None:
        return None

    explanation = str(raw.get("explanation", "")).strip()
    return MCQ(
        question=question,
        options=options,
        correct_index=correct_index,
        explanation=explanation,
        source_pages=source_pages,
    )


def generate_mcqs(
    retriever: DocumentRetriever,
    count: int = 5,
    topic: str | None = None,
) -> tuple[list[MCQ], list[int], str | None]:
    """Generate MCQs grounded in retrieved context.

    Returns (mcqs, source_pages, model_id).
    """
    query = topic or "important concepts definitions key facts"
    retrieved = retriever.retrieve(query, top_k=min(8, len(retriever.chunks)))
    if len(retrieved) < 2:
        # Fall back to leading chunks so generation still has material.
        from modules.retriever import RetrievedChunk as RC

        retrieved = [RC(chunk=c, score=0.0) for c in retriever.chunks[:6]]

    pages = sorted({r.chunk.page_number for r in retrieved})
    context = retriever.format_context(retrieved)
    if not context:
        raise ValueError("No document text available to generate MCQs.")

    count = max(1, min(count, 10))
    user_prompt = (
        f"Document context:\n{context}\n\n"
        f"Create exactly {count} multiple-choice questions for a student quiz.\n"
        "Rules:\n"
        "- Each question must be answerable from the context only.\n"
        "- Provide exactly 4 options.\n"
        "- One correct answer.\n"
        "- Return ONLY valid JSON: a list of objects with keys "
        'question, options (list of 4 strings), correct_index (0-3), explanation.\n'
        "- Do not wrap the JSON in markdown fences."
    )
    response = chat(
        [
            {
                "role": "system",
                "content": (
                    "You generate fair study quiz questions from provided context only. "
                    "Output JSON only."
                ),
            },
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
        max_tokens=2048,
    )

    raw_list = _extract_json_array(response.content)
    mcqs: list[MCQ] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        mcq = _normalize_mcq(item, pages)
        if mcq:
            mcqs.append(mcq)
        if len(mcqs) >= count:
            break

    if not mcqs:
        raise ValueError(
            "Could not parse MCQs from the model response. Try again, or check the model output."
        )
    return mcqs, pages, response.model


def score_quiz(mcqs: list[MCQ], answers: list[int | None]) -> QuizResult:
    details = []
    correct = 0
    for i, mcq in enumerate(mcqs):
        selected = answers[i] if i < len(answers) else None
        is_correct = selected is not None and selected == mcq.correct_index
        if is_correct:
            correct += 1
        details.append(
            {
                "index": i,
                "question": mcq.question,
                "selected": selected,
                "correct_index": mcq.correct_index,
                "is_correct": is_correct,
                "explanation": mcq.explanation,
                "options": mcq.options,
            }
        )
    return QuizResult(total=len(mcqs), correct=correct, details=details)


# Re-export for callers that want the exception type nearby.
__all__ = [
    "GroundedAnswer",
    "MCQ",
    "QuizResult",
    "ask_question",
    "explain_topic",
    "summarize_document",
    "generate_mcqs",
    "score_quiz",
    "LLMUnavailableError",
    "LLMResponse",
]
