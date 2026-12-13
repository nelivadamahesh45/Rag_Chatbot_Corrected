# Corrected RAG Chatbot — Clean Flow

## Project flow
1. `config.py` — central settings and paths
2. `ingest.py` — reads PDF, DOCX and TXT files, then splits them into chunks
3. `embeddings.py` — loads BAAI/bge-base-en-v1.5 and creates embeddings
4. `vector_store.py` — rebuilds and stores chunks in ChromaDB
5. `retriever.py` — embeds a question and retrieves relevant chunks
6. `llm.py` — sends question + retrieved context to Gemini
7. `app.py` — Streamlit interface

## Setup
1. Extract the project.
2. Open the project folder in VS Code.
3. Create and activate a virtual environment.
4. Install packages: `pip install -r requirements.txt`
5. Copy `.env.example` to `.env` and add your Gemini API key.
6. Put your PDF/DOCX/TXT documents in `documents/`.
7. Build the vector database: `python vector_store.py`
8. Start the chatbot: `streamlit run app.py`

## Important
Running `python vector_store.py` intentionally rebuilds the collection, deleting its previous contents. Run it only when you want to re-ingest the documents.
