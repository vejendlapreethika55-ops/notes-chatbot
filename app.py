"""Web page for the notes chatbot. Run: streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st
from sentence_transformers import SentenceTransformer

from rag import load_chunks, search


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def embed(texts):
    return load_model().encode(texts, normalize_embeddings=True)


st.title("Chat with your notes")
files = st.file_uploader("Upload notes", type=["txt", "pdf"], accept_multiple_files=True)
question = st.text_input("Ask a question")

if files and question:
    with tempfile.TemporaryDirectory() as folder:
        for file in files:
            (Path(folder) / Path(file.name).name).write_bytes(file.getvalue())
        chunks = load_chunks(folder)
    if not chunks:
        st.warning("No text found. Scanned PDFs are not supported.")
    else:
        vectors = embed([c["text"] for c in chunks])
        for score, chunk in search(question, chunks, vectors, embed):
            st.subheader(f"{chunk['source']} (score {score:.2f})")
            st.write(chunk["text"])
