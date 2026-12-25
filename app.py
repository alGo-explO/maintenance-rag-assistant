"""Streamlit entry point for the maintenance assistant."""

import logging
import os
from pathlib import Path

import streamlit as st
from chromadb.errors import ChromaError
from streamlit.errors import StreamlitSecretNotFoundError

from maintenance_rag.assistant import NO_ANSWER, Answer, ask
from maintenance_rag.documents import Chunk, load_chunks
from maintenance_rag.gemini import DEFAULT_ANSWER_MODEL, EMBEDDING_VERSION, GeminiClient, GeminiError
from maintenance_rag.index import open_index

ROOT = Path(__file__).resolve().parent
QUESTIONS = (
    ("Blank printer labels", "What should I check first if the Atlas LP-20 is printing blank labels?"),
    ("Display shows No Signal", "What should I do when the Cove display shows No Signal with a laptop on the dock?"),
    ("Maintenance ticket details", "What details are required in a workplace maintenance ticket?"),
    ("Outside the knowledge base", "What is the elevator inspection interval?"),
)


def setting(name: str, default: str = "") -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, default)).strip()
    except StreamlitSecretNotFoundError:
        return default


@st.cache_resource(show_spinner=False)
def get_index(chunks: tuple[Chunk, ...], embedding_version: str, _gemini: GeminiClient):
    return open_index(ROOT / ".chroma", chunks, embedding_version, _gemini.embed_documents)


def choose_question(question: str) -> None:
    st.session_state.question = question
    st.session_state.pop("result", None)


def show_answer(question: str, answer: Answer) -> None:
    st.subheader("Answer")
    st.caption(question)
    if answer.excerpts:
        with st.container(border=True):
            for excerpt in answer.excerpts:
                chunk = answer.retrieved[excerpt.source - 1].chunk
                st.text(excerpt.text)
                st.caption(f"[{excerpt.source}] {chunk.title} · {chunk.section}")
    else:
        st.info(NO_ANSWER)

    if answer.retrieved:
        st.subheader("Retrieved passages")
        st.caption("Ranked by cosine similarity. Passages cited in the answer are marked.")
        cited = {excerpt.source for excerpt in answer.excerpts}
        for rank, hit in enumerate(answer.retrieved, start=1):
            chunk = hit.chunk
            label = f"[{rank}] {chunk.title} · {chunk.section}"
            if rank in cited:
                label += " · Cited"
            with st.expander(label, expanded=rank in cited):
                st.caption(f"{chunk.filename} · Cosine similarity {hit.similarity:.3f}")
                st.text(chunk.text)


def main() -> None:
    st.set_page_config(page_title="Maintenance Desk", page_icon="🛠️", layout="centered")
    st.title("Maintenance Desk")
    st.write("Ask a maintenance question and see which passages support the answer.")

    try:
        chunks = load_chunks(ROOT / "knowledge_base")
    except (ValueError, OSError) as exc:
        st.error(f"The knowledge base could not be loaded. {exc}")
        return

    with st.sidebar:
        st.subheader("Try a question")
        for label, question in QUESTIONS:
            st.button(label, on_click=choose_question, args=(question,), width="stretch")

        documents = dict.fromkeys((chunk.filename, chunk.title) for chunk in chunks)
        st.subheader("Knowledge base")
        st.caption(f"{len(documents)} fictional documents · {len(chunks)} passages")
        for filename, title in documents:
            with st.expander(title):
                for chunk in chunks:
                    if chunk.filename == filename:
                        st.write(f"**{chunk.section}**")
                        st.text(chunk.text)

    api_key = setting("GEMINI_API_KEY")
    if not api_key:
        st.info(
            "Set GEMINI_API_KEY in the environment or Streamlit secrets to enable answers. "
            "The sample documents are available in the sidebar."
        )

    with st.form("ask_question"):
        question = st.text_input(
            "Maintenance question",
            placeholder="What should I check if the printer skips labels?",
            key="question",
            max_chars=600,
        )
        submitted = st.form_submit_button("Ask the knowledge base", type="primary", disabled=not api_key)

    if submitted:
        st.session_state.pop("result", None)
        question = question.strip()
        if not question:
            st.warning("Enter a maintenance question.")
        else:
            gemini = GeminiClient(api_key, setting("GEMINI_ANSWER_MODEL", DEFAULT_ANSWER_MODEL))
            try:
                with st.spinner("Searching the knowledge base…"):
                    collection = get_index(chunks, EMBEDDING_VERSION, gemini)
                    answer = ask(question, collection, gemini)
                st.session_state.result = (question, answer)
            except GeminiError as exc:
                st.error(str(exc))
            except (ChromaError, OSError):
                logging.exception("Could not open or query the Chroma index")
                st.error("The search index is unavailable. Please try again.")

    if "result" in st.session_state:
        show_answer(*st.session_state.result)


if __name__ == "__main__":
    main()
