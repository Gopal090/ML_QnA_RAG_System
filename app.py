"""Streamlit chat UI.   Run:  streamlit run app.py"""

import streamlit as st

from src.pipeline import RAGPipeline

st.set_page_config(page_title="ML QnA RAG System", page_icon=None, layout="centered")


@st.cache_resource(show_spinner="Loading models...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


pipeline = load_pipeline()

st.title("ML QnA RAG System")
st.caption("Ask machine learning questions. Answers come only from the textbook *Dive into Deep Learning* and cite PDF pages.")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Passages used (top-k)", 1, 10, 5)
    st.metric("Indexed chunks", pipeline.store.count())
    if pipeline.store.count() == 0:
        st.error("Index is empty. Run `python main.py ingest` first.")
    st.markdown("Book: *Dive into Deep Learning* (CC BY-SA 4.0)")

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for s in msg.get("sources", []):
            with st.expander(f"[{s['rank']}] PDF page {s['page']}  |  score {s['score']:.2f}"):
                st.write(s["text"])

question = st.chat_input("e.g. What is dropout and why does it help?")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the book..."):
            try:
                result = pipeline.ask(question, top_k=top_k)
            except RuntimeError as e:
                st.error(str(e))
                st.stop()
        st.markdown(result["answer"])
        for s in result["sources"]:
            with st.expander(f"[{s['rank']}] PDF page {s['page']}  |  score {s['score']:.2f}"):
                st.write(s["text"])
    st.session_state.history.append({"role": "assistant", "content": result["answer"], "sources": result["sources"]})
