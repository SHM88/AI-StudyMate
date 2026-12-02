"""AI StudyMate — Streamlit study assistant (local LM Studio + TF-IDF RAG)."""

from __future__ import annotations

import streamlit as st

import config
from modules import llm_client
from modules.pdf_reader import EmptyPDFError, load_and_chunk
from modules.retriever import DocumentRetriever
from modules.study_tools import (
    LLMUnavailableError,
    ask_question,
    explain_topic,
    generate_mcqs,
    score_quiz,
    summarize_document,
)


st.set_page_config(
    page_title="AI StudyMate",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_state() -> None:
    defaults = {
        "pdf_name": None,
        "pages": None,
        "chunks": None,
        "retriever": None,
        "chat_history": [],
        "mcqs": [],
        "quiz_submitted": False,
        "quiz_result": None,
        "server_status": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar() -> str:
    with st.sidebar:
        st.title("AI StudyMate")
        st.caption("Local study assistant · LM Studio")

        mode = st.radio(
            "Mode",
            ["Chat Q&A", "Explain", "Summarize", "MCQ Generator", "Quiz"],
            label_visibility="collapsed",
        )

        st.divider()
        st.subheader("Document")
        uploaded = st.file_uploader("Upload lecture PDF", type=["pdf"])

        if uploaded is not None:
            # Re-process when a new file arrives.
            if (
                st.session_state.pdf_name != uploaded.name
                or st.session_state.retriever is None
            ):
                try:
                    raw = uploaded.getvalue()
                    pages, chunks = load_and_chunk(raw)
                    st.session_state.pdf_name = uploaded.name
                    st.session_state.pages = pages
                    st.session_state.chunks = chunks
                    st.session_state.retriever = DocumentRetriever(chunks)
                    st.session_state.chat_history = []
                    st.session_state.mcqs = []
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_result = None
                    st.success(
                        f"Loaded **{uploaded.name}** — "
                        f"{len(pages)} page(s), {len(chunks)} chunk(s)."
                    )
                except EmptyPDFError as exc:
                    st.session_state.retriever = None
                    st.session_state.pages = None
                    st.session_state.chunks = None
                    st.error(str(exc))
                except Exception as exc:  # noqa: BLE001
                    st.session_state.retriever = None
                    st.error(f"Could not read this PDF: {exc}")
            else:
                st.info(
                    f"Using **{st.session_state.pdf_name}** "
                    f"({len(st.session_state.chunks)} chunks)."
                )
        elif st.session_state.retriever is not None:
            st.info(f"Using **{st.session_state.pdf_name}**.")
        else:
            st.warning("Upload a text-based PDF to get started.")

        st.divider()
        st.subheader("LM Studio")
        st.code(f"{config.LM_STUDIO_BASE_URL}\nmodel: {config.MODEL_ID}", language=None)
        if st.button("Check connection", use_container_width=True):
            ok, message = llm_client.check_server()
            st.session_state.server_status = (ok, message)
        if st.session_state.server_status:
            ok, message = st.session_state.server_status
            if ok:
                st.success(message)
            else:
                st.error(message)

        st.caption(
            "UI and PDF tools work without LM Studio. "
            "Q&A / explain / summarize / MCQ need the local server."
        )
    return mode


def require_document() -> DocumentRetriever | None:
    if st.session_state.retriever is None:
        st.info("Upload a PDF in the sidebar first.")
        return None
    return st.session_state.retriever


def show_sources(pages: list[int], retrieved) -> None:
    if pages:
        st.caption("Source pages: " + ", ".join(f"p.{p}" for p in pages))
    if retrieved:
        with st.expander("Retrieved passages"):
            for item in retrieved:
                st.markdown(f"**Page {item.chunk.page_number}** (score {item.score:.3f})")
                st.write(item.chunk.text)


def handle_llm_error(exc: Exception) -> None:
    st.error(str(exc))


def page_chat() -> None:
    st.header("Chat Q&A")
    st.write(
        "Ask questions grounded in your uploaded lecture notes. "
        "Answers cite source pages when available."
    )
    retriever = require_document()

    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("pages"):
                st.caption(
                    "Source pages: " + ", ".join(f"p.{p}" for p in turn["pages"])
                )

    prompt = st.chat_input("Ask about the document…")
    if prompt and retriever is not None:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving context and asking the local model…"):
                    result = ask_question(prompt, retriever)
                st.markdown(result.answer)
                show_sources(result.source_pages, result.retrieved)
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": result.answer,
                        "pages": result.source_pages,
                    }
                )
            except LLMUnavailableError as exc:
                handle_llm_error(exc)
                st.session_state.chat_history.pop()  # remove unanswered user turn


def page_explain() -> None:
    st.header("Explain a topic")
    st.write("Get a simpler explanation with examples, grounded in the PDF.")
    retriever = require_document()
    topic = st.text_input("Topic", placeholder="e.g. primary key and foreign key")
    if st.button("Explain", type="primary", disabled=not topic) and retriever:
        try:
            with st.spinner("Explaining…"):
                result = explain_topic(topic, retriever)
            st.markdown(result.answer)
            show_sources(result.source_pages, result.retrieved)
        except LLMUnavailableError as exc:
            handle_llm_error(exc)


def page_summarize() -> None:
    st.header("Summarize")
    st.write("Create a concise chapter or lecture summary from the uploaded PDF.")
    retriever = require_document()
    focus = st.text_input(
        "Optional focus (chapter, section, or theme)",
        placeholder="Leave blank to summarize overall content",
    )
    if st.button("Summarize", type="primary") and retriever:
        try:
            with st.spinner("Summarizing…"):
                result = summarize_document(retriever, focus=focus or None)
            st.markdown(result.answer)
            show_sources(result.source_pages, result.retrieved)
        except LLMUnavailableError as exc:
            handle_llm_error(exc)


def page_mcq() -> None:
    st.header("MCQ generator")
    st.write(
        "Generate four-option multiple-choice questions from the document. "
        "Review them before using in any graded setting."
    )
    retriever = require_document()
    col1, col2 = st.columns(2)
    with col1:
        count = st.slider(
            "Number of questions",
            min_value=1,
            max_value=config.MAX_MCQ_COUNT,
            value=config.DEFAULT_MCQ_COUNT,
        )
    with col2:
        topic = st.text_input("Optional topic focus", placeholder="e.g. normalization")

    if st.button("Generate MCQs", type="primary") and retriever:
        try:
            with st.spinner("Generating questions…"):
                mcqs, pages, _model = generate_mcqs(
                    retriever, count=count, topic=topic or None
                )
            st.session_state.mcqs = mcqs
            st.session_state.quiz_submitted = False
            st.session_state.quiz_result = None
            st.success(f"Generated {len(mcqs)} question(s). Sources: {pages or 'n/a'}")
        except LLMUnavailableError as exc:
            handle_llm_error(exc)
        except ValueError as exc:
            st.error(str(exc))

    if st.session_state.mcqs:
        for i, mcq in enumerate(st.session_state.mcqs, start=1):
            st.markdown(f"**Q{i}. {mcq.question}**")
            for j, option in enumerate(mcq.options):
                marker = "✓" if j == mcq.correct_index else "•"
                st.write(f"{marker} {chr(65 + j)}. {option}")
            if mcq.explanation:
                st.caption(f"Explanation: {mcq.explanation}")
            st.divider()


def page_quiz() -> None:
    st.header("Quiz mode")
    st.write("Answer generated MCQs and see your score.")
    if not st.session_state.mcqs:
        st.info("Generate MCQs first (MCQ Generator mode), then come back here.")
        return

    with st.form("quiz_form"):
        answers: list[int | None] = []
        for i, mcq in enumerate(st.session_state.mcqs):
            st.markdown(f"**Q{i + 1}. {mcq.question}**")
            choice = st.radio(
                f"q_{i}",
                options=list(range(4)),
                format_func=lambda j, opts=mcq.options: f"{chr(65 + j)}. {opts[j]}",
                index=None,
                key=f"quiz_choice_{i}",
            )
            answers.append(choice)
            st.divider()
        submitted = st.form_submit_button("Submit quiz", type="primary")

    if submitted:
        result = score_quiz(st.session_state.mcqs, answers)
        st.session_state.quiz_result = result
        st.session_state.quiz_submitted = True

    if st.session_state.quiz_submitted and st.session_state.quiz_result:
        result = st.session_state.quiz_result
        st.success(
            f"Score: **{result.correct}/{result.total}** "
            f"({result.score_percent:.0f}%)"
        )
        for detail in result.details:
            status = "Correct" if detail["is_correct"] else "Incorrect"
            st.markdown(f"**Q{detail['index'] + 1} — {status}**")
            if detail["selected"] is None:
                st.write("You did not select an answer.")
            else:
                st.write(
                    f"Your answer: {chr(65 + detail['selected'])}. "
                    f"{detail['options'][detail['selected']]}"
                )
            st.write(
                f"Correct: {chr(65 + detail['correct_index'])}. "
                f"{detail['options'][detail['correct_index']]}"
            )
            if detail["explanation"]:
                st.caption(detail["explanation"])
            st.divider()


def main() -> None:
    init_state()
    mode = render_sidebar()

    st.title("AI StudyMate")
    st.markdown(
        "Upload lecture PDFs, ask grounded questions, explain topics, "
        "summarize chapters, and practice with MCQ quizzes — all via a "
        "**local** LM Studio model (no paid external AI APIs)."
    )

    if mode == "Chat Q&A":
        page_chat()
    elif mode == "Explain":
        page_explain()
    elif mode == "Summarize":
        page_summarize()
    elif mode == "MCQ Generator":
        page_mcq()
    else:
        page_quiz()


if __name__ == "__main__":
    main()
