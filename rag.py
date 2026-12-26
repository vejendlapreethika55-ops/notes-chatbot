"""Ask questions about your own notes (Retrieval-Augmented Generation)."""
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np


def chunk_text(text, size=80, overlap=20):
    """Split text into overlapping chunks of words."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size])
            for i in range(0, max(len(words) - overlap, 1), step) if words]


def read_file(path):
    """Return the text of a .txt or .pdf file."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def load_chunks(folder):
    chunks = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in (".txt", ".pdf"):
            continue
        for piece in chunk_text(read_file(path)):
            chunks.append({"source": path.name, "text": piece})
    return chunks


def search(question, chunks, vectors, embed, k=3):
    """Return the k chunks most similar to the question."""
    scores = vectors @ embed([question])[0]
    best = np.argsort(scores)[::-1][:k]
    return [(float(scores[i]), chunks[i]) for i in best]


def build_prompt(question, results):
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for _, c in results)
    return ("Answer using only the notes below. If the answer is not there, "
            f"say you don't know.\n\nNotes:\n{context}\n\nQuestion: {question}")


def ask_ollama(prompt, model):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    request = urllib.request.Request(
        "http://localhost:11434/api/generate", body,
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["response"]


def main():
    from sentence_transformers import SentenceTransformer

    chunks = load_chunks(sys.argv[1] if len(sys.argv) > 1 else "notes")
    if not chunks:
        sys.exit("No text found. Add .txt or .pdf files to the notes folder.")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed(texts):
        return model.encode(texts, normalize_embeddings=True)

    vectors = embed([c["text"] for c in chunks])
    llm = os.getenv("OLLAMA_MODEL")

    print("Ask a question (or type 'exit').")
    while True:
        question = input("\n> ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue
        results = search(question, chunks, vectors, embed)
        if llm:
            try:
                print(ask_ollama(build_prompt(question, results), llm))
                print("Sources:", ", ".join(sorted({c["source"] for _, c in results})))
                continue
            except OSError as error:
                print(f"Could not reach Ollama ({error}). Showing notes instead.")
        for score, chunk in results:
            print(f"\n[{chunk['source']} | score {score:.2f}]\n{chunk['text']}")


if __name__ == "__main__":
    main()
