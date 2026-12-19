# Personal_RAG_Ai
Personal RAG Assistant web app built with Python, Streamlit, ChromaDB, SentenceTransformers, and Gemini API for grounded Q&amp;A with citations over PDF, TXT, and MD files.
# Personal RAG Assistant

A zero-cost, lightweight Retrieval-Augmented Generation (RAG) web application for asking grounded questions over local PDF, TXT, and Markdown documents with source and page citations.

## Overview

This project indexes documents stored in `data/` into a persistent local ChromaDB collection (`personal_docs`) using local embeddings, then retrieves relevant chunks to generate answers with Google Gemini.

## Tech Stack

- **UI:** Streamlit (`app.py`)
- **Document Parsing:** `pypdf` (PDF) and UTF-8 text readers (TXT, MD)
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector Store:** ChromaDB (`PersistentClient` in `chroma_db/`)
- **LLM:** Google Gemini via `google-genai` (`gemini-2.5-flash`)
- **Config:** `python-dotenv` (`.env`)

## Project Structure

```text
Personal_RAG_AI/
├── data/               # Source PDF, TXT, and MD files (ignored by Git)
├── chroma_db/          # Persistent vector database (ignored by Git)
├── src/
│   ├── ingest.py       # Extracts text, chunks pages, embeds, and upserts into ChromaDB
│   └── rag.py          # Retrieves context from ChromaDB and queries Gemini with citations
├── app.py              # Streamlit web interface with upload, re-indexing, and chat UI
├── requirements.txt    # Python dependencies
├── .gitignore          # Git ignore rules for venv, secrets, and local data
└── .env                # Local environment variables (ignored by Git)
```

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root and add your API key:

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

## Usage

1. Place PDF, TXT, or MD files inside `data/` and run ingestion:

   ```bash
   python src/ingest.py
   ```

2. Test retrieval and Q&A from the terminal:

   ```bash
   python src/rag.py
   ```

3. Launch the web application:

   ```bash
   streamlit run app.py
   ```

## Notes

- Keep `.env`, `venv/`, `chroma_db/`, and personal files in `data/` out of version control using `.gitignore`.
- If the answer is not present in the indexed chunks, the system prompt instructs the model to state that the information could not be found.
