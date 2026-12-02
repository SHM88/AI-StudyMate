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

# Academic-calm palette: deep teal ink, cool paper wash, amber accent.
# Typography: Fraunces (brand) + Outfit (UI) via Google Fonts.
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650;9..144,700&family=Outfit:wght@400;500;600;700&display=swap');

:root {
  --ink: #0B2E2B;
  --ink-soft: #1A4540;
  --paper: #DCE8E3;
  --paper-deep: #C9DBD4;
  --paper-bright: #EEF5F2;
  --accent: #C8963E;
  --accent-deep: #A67A2E;
  --accent-soft: rgba(200, 150, 62, 0.18);
  --muted: #4F6A64;
  --line: rgba(11, 46, 43, 0.14);
  --radius: 12px;
  --font-brand: "Fraunces", "Iowan Old Style", "Palatino Linotype", serif;
  --font-ui: "Outfit", "Avenir Next", "Segoe UI", sans-serif;
}

/* Avoid [class*="css"] — that selector breaks Streamlit emotion layouts. */
html, body, .stApp, .stMarkdown, p, label, button, input, textarea {
  font-family: var(--font-ui);
}

.stApp {
  background:
    radial-gradient(1100px 520px at 8% -8%, rgba(200, 150, 62, 0.22), transparent 58%),
    radial-gradient(900px 480px at 100% 4%, rgba(11, 46, 43, 0.18), transparent 52%),
    linear-gradient(165deg, var(--paper-bright) 0%, var(--paper) 42%, var(--paper-deep) 100%) !important;
  color: var(--ink);
}

.stApp > header {
  background: transparent;
}

[data-testid="stAppViewContainer"] > .main {
  animation: studymate-fade-in 0.55s ease-out both;
}

@keyframes studymate-fade-in {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}

.main .block-container {
  padding-top: 1.35rem !important;
  padding-bottom: 3rem !important;
  max-width: 900px;
}

/* Brand / headings — Fraunces; mode titles stay quieter than the hero */
.main h1,
.studymate-brand,
[data-testid="stMarkdownContainer"] h1.studymate-brand {
  font-family: var(--font-brand) !important;
  font-weight: 700 !important;
  letter-spacing: -0.03em !important;
  color: var(--ink) !important;
  line-height: 1.05 !important;
}

.main h2, .main h3 {
  font-family: var(--font-ui) !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
  color: var(--ink-soft) !important;
}

/* Sidebar shell */
section[data-testid="stSidebar"] {
  background:
    linear-gradient(180deg, #12403B 0%, var(--ink) 48%, #061A18 100%) !important;
  border-right: 1px solid rgba(255, 255, 255, 0.06);
}

section[data-testid="stSidebar"] > div {
  background: transparent !important;
}

section[data-testid="stSidebar"] .studymate-sidebar-brand {
  font-family: var(--font-brand) !important;
  font-size: 1.45rem !important;
  font-weight: 650 !important;
  line-height: 1.2 !important;
  margin: 0.15rem 0 0.2rem 0 !important;
  color: #F4F9F7 !important;
}

section[data-testid="stSidebar"] .studymate-sidebar-tag {
  color: rgba(232, 240, 237, 0.7) !important;
  font-size: 0.86rem !important;
  margin: 0 0 1rem 0 !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stCaption"],
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] span {
  color: rgba(244, 249, 247, 0.9) !important;
}

section[data-testid="stSidebar"] hr {
  border-color: rgba(232, 240, 237, 0.16) !important;
  margin: 0.9rem 0;
}

section[data-testid="stSidebar"] .stRadio > label {
  display: none;
}

section[data-testid="stSidebar"] .stRadio [role="radiogroup"] label {
  background: transparent;
  border: 1px solid transparent;
  border-radius: 10px;
  padding: 0.45rem 0.65rem;
  margin-bottom: 0.2rem;
  transition: background 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
}

section[data-testid="stSidebar"] .stRadio [role="radiogroup"] label:hover {
  background: rgba(244, 249, 247, 0.08);
  border-color: rgba(200, 150, 62, 0.4);
  transform: translateX(2px);
}

section[data-testid="stSidebar"] .stRadio [role="radiogroup"] label:has(input:checked) {
  background: rgba(200, 150, 62, 0.2);
  border-color: rgba(200, 150, 62, 0.6);
}

/* Keep light Streamlit widgets readable on the dark sidebar */
section[data-testid="stSidebar"] [data-testid="stAlert"],
section[data-testid="stSidebar"] [data-testid="stAlert"] > div,
section[data-testid="stSidebar"] div[data-baseweb="notification"],
section[data-testid="stSidebar"] [data-testid="stNotification"],
section[data-testid="stSidebar"] .stAlert {
  background: rgba(8, 28, 26, 0.82) !important;
  background-color: rgba(8, 28, 26, 0.82) !important;
  border: 1px solid rgba(200, 150, 62, 0.4) !important;
  color: #F4F9F7 !important;
}

section[data-testid="stSidebar"] [data-testid="stAlert"] *,
section[data-testid="stSidebar"] div[data-baseweb="notification"] *,
section[data-testid="stSidebar"] [data-testid="stNotification"] *,
section[data-testid="stSidebar"] .stAlert * {
  color: #F4F9F7 !important;
  background-color: transparent !important;
}

section[data-testid="stSidebar"] .studymate-sidebar-note {
  margin: 0.55rem 0 0.25rem 0;
  padding: 0.65rem 0.75rem;
  border-radius: 10px;
  border: 1px solid rgba(200, 150, 62, 0.4);
  background: rgba(8, 28, 26, 0.55);
  color: #F4F9F7 !important;
  font-size: 0.9rem;
  line-height: 1.4;
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *,
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] .stCaption * {
  color: rgba(232, 240, 237, 0.82) !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
  background: transparent;
  border-radius: 12px;
  padding: 0.15rem 0;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
  color: #E8F0ED !important;
  background: rgba(0, 0, 0, 0.28) !important;
  border: 1px dashed rgba(232, 240, 237, 0.28) !important;
  border-radius: 10px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
  color: #E8F0ED !important;
  background: transparent !important;
}

section[data-testid="stSidebar"] [data-testid="stCode"],
section[data-testid="stSidebar"] .stCode,
section[data-testid="stSidebar"] pre,
section[data-testid="stSidebar"] code {
  background: rgba(0, 0, 0, 0.38) !important;
  color: #E8F0ED !important;
  border: 1px solid rgba(232, 240, 237, 0.14) !important;
  border-radius: 10px !important;
}

section[data-testid="stSidebar"] button {
  background: rgba(244, 249, 247, 0.08) !important;
  border: 1px solid rgba(200, 150, 62, 0.45) !important;
  color: #F4F9F7 !important;
  border-radius: 10px !important;
  transition: background 0.2s ease, border-color 0.2s ease, transform 0.15s ease;
}

section[data-testid="stSidebar"] button:hover {
  background: rgba(200, 150, 62, 0.22) !important;
  border-color: var(--accent) !important;
  transform: translateY(-1px);
}

/* Hero — brand must outrank mode titles */
.studymate-hero {
  margin: 0.15rem 0 1.35rem 0;
  padding: 0.1rem 0 1.2rem 0;
  border-bottom: 1px solid var(--line);
  animation: studymate-fade-in 0.7s ease-out both;
}

.studymate-brand,
[data-testid="stMarkdownContainer"] .studymate-brand,
.main [data-testid="stMarkdownContainer"] h1.studymate-brand {
  font-family: var(--font-brand) !important;
  font-size: clamp(2.75rem, 6.5vw, 3.85rem) !important;
  font-weight: 700 !important;
  line-height: 1.05 !important;
  margin: 0 0 0.65rem 0 !important;
  padding: 0 !important;
  color: var(--ink) !important;
}

.studymate-lede,
[data-testid="stMarkdownContainer"] .studymate-lede {
  font-family: var(--font-ui) !important;
  font-size: 1.08rem !important;
  line-height: 1.55 !important;
  color: var(--muted) !important;
  max-width: 36rem;
  margin: 0 !important;
}

.studymate-mode,
[data-testid="stMarkdownContainer"] .studymate-mode {
  display: inline-block !important;
  margin-top: 1.05rem !important;
  font-family: var(--font-ui) !important;
  font-size: 0.76rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.09em !important;
  text-transform: uppercase !important;
  color: var(--ink-soft) !important;
  border-bottom: 2px solid var(--accent) !important;
  padding-bottom: 0.12rem !important;
}

/* Mode section titles — supporting, not competing with brand */
.main h2 {
  margin-top: 0.2rem !important;
  margin-bottom: 0.35rem !important;
  font-size: 1.28rem !important;
}

.main [data-testid="stMarkdownContainer"] p {
  color: var(--ink-soft);
}

/* Buttons */
.stButton > button, .stFormSubmitButton > button {
  font-family: var(--font-ui) !important;
  font-weight: 600 !important;
  border-radius: 10px !important;
  border: 1px solid transparent !important;
  transition: background 0.2s ease, box-shadow 0.2s ease, transform 0.15s ease,
    border-color 0.2s ease !important;
}

.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"],
button[kind="primary"] {
  background: var(--ink) !important;
  color: #F4F9F7 !important;
  border-color: var(--ink) !important;
  box-shadow: 0 8px 20px rgba(11, 46, 43, 0.18);
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
button[kind="primary"]:hover {
  background: var(--ink-soft) !important;
  border-color: var(--accent) !important;
  transform: translateY(-1px);
  box-shadow: 0 10px 24px rgba(11, 46, 43, 0.22);
}

.stButton > button:active,
.stFormSubmitButton > button:active,
button[kind="primary"]:active {
  transform: translateY(0) scale(0.98);
}

/* Inputs */
.stTextInput input, .stTextArea textarea, .stNumberInput input {
  border-radius: 10px !important;
  border-color: var(--line) !important;
  background: rgba(244, 249, 247, 0.78) !important;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px var(--accent-soft) !important;
}

/* Chat contrast */
[data-testid="stChatMessage"] {
  background: rgba(244, 249, 247, 0.78) !important;
  border: 1px solid var(--line) !important;
  border-radius: var(--radius) !important;
  padding: 0.65rem 0.85rem !important;
  margin-bottom: 0.55rem;
  box-shadow: none !important;
  transition: border-color 0.2s ease;
}

[data-testid="stChatMessage"]:hover {
  border-color: rgba(200, 150, 62, 0.4) !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
  color: var(--ink) !important;
}

/* Main-area alerts */
.main [data-testid="stAlert"] {
  border-radius: 12px !important;
  border: 1px solid var(--line) !important;
  background: rgba(244, 249, 247, 0.88) !important;
}

[data-testid="stExpander"] {
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
  background: rgba(244, 249, 247, 0.5);
}

hr {
  border-color: var(--line) !important;
}

@media (max-width: 768px) {
  .main .block-container {
    padding-top: 1rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
  }
  .studymate-brand,
  [data-testid="stMarkdownContainer"] .studymate-brand,
  .main [data-testid="stMarkdownContainer"] h1.studymate-brand {
    font-size: 2.35rem !important;
  }
  .studymate-lede,
  [data-testid="stMarkdownContainer"] .studymate-lede {
    font-size: 0.98rem !important;
  }
}
</style>
"""


def inject_styles() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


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
        st.markdown(
            '<p class="studymate-sidebar-brand">AI StudyMate</p>'
            '<p class="studymate-sidebar-tag">Local study assistant · LM Studio</p>',
            unsafe_allow_html=True,
        )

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
                st.markdown(
                    f'<div class="studymate-sidebar-note">Using '
                    f"<strong>{st.session_state.pdf_name}</strong> "
                    f"({len(st.session_state.chunks)} chunks).</div>",
                    unsafe_allow_html=True,
                )
        elif st.session_state.retriever is not None:
            st.markdown(
                f'<div class="studymate-sidebar-note">Using '
                f"<strong>{st.session_state.pdf_name}</strong>.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="studymate-sidebar-note">'
                "Upload a text-based PDF to get started."
                "</div>",
                unsafe_allow_html=True,
            )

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


def render_hero(mode: str) -> None:
    st.markdown(
        f"""
        <div class="studymate-hero">
          <h1 class="studymate-brand">AI StudyMate</h1>
          <p class="studymate-lede">
            Upload lecture PDFs, ask grounded questions, explain topics,
            summarize chapters, and practice with quizzes — all through a
            local LM Studio model.
          </p>
          <span class="studymate-mode">{mode}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
    inject_styles()
    init_state()
    mode = render_sidebar()
    render_hero(mode)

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
