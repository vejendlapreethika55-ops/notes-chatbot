# Notes Chatbot (RAG)

Live demo: https://preetika-notes-chatbot.streamlit.app

Ask questions about your own study notes. It splits notes into chunks, turns them
into embeddings and finds the most relevant ones. With Ollama, a local model
writes an answer from those chunks.

## Run
    pip install -r requirements.txt
    python rag.py          # terminal
    streamlit run app.py   # web page

Notes can be .txt or .pdf files. Scanned (photo) PDFs are not supported.

The first run downloads the embedding model, so it needs internet.

## Optional: written answers (free, local)
Install Ollama from https://ollama.com, pull a small model, then set
`OLLAMA_MODEL` to its name before running.

## Test
    python -m unittest discover tests

## Next steps
- Put the app online
- Read scanned PDFs
- Measure how often the right chunk is found
