from pathlib import Path
import streamlit as st

from src.ingest import DATA_DIR, ingest_documents
from src.rag import answer_question

st.set_page_config(page_title="Personal RAG Assistant", layout="wide")
st.title("Personal RAG Assistant")
st.caption("Ask questions grounded in your uploaded PDF, TXT, and MD documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Save & Index Files", type="primary", use_container_width=True):
        DATA_DIR.mkdir(exist_ok=True)
        saved_count = 0
        for uf in uploaded_files or []:
            target = DATA_DIR / Path(uf.name).name
            target.write_bytes(uf.getbuffer())
            saved_count += 1

        with st.spinner("Indexing documents..."):
            total_chunks = ingest_documents()
        st.success(f"Saved {saved_count} file(s). Indexed {total_chunks} chunk(s).")

    st.divider()
    top_k = st.slider("Retrieved chunks (top_k)", min_value=1, max_value=8, value=4)

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + ", ".join(msg["sources"]))

prompt = st.chat_input("Ask something about your documents...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                result = answer_question(prompt, top_k=top_k)
                answer = result["answer"]
                sources = result["sources"]
                st.markdown(answer)
                if sources:
                    st.caption("Sources: " + ", ".join(sources))
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as exc:
                error_msg = f"Error: {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg, "sources": []}
                )