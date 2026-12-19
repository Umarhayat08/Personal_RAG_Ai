import os
from pathlib import Path
import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

load_dotenv()

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "personal_docs"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = (
    "You are a personal document Q&A assistant. "
    "Answer strictly using the provided context chunks. "
    "If the answer is not in the context, reply exactly: "
    "'I could not find that information in your documents.' "
    "Include inline citations like for every claim."
)


def retrieve_context(question: str, top_k: int = 4) -> list[dict]:
    if not CHROMA_DIR.exists():
        return []

    model = SentenceTransformer(EMBED_MODEL_NAME)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    if collection.count() == 0:
        return []

    query_embedding = model.encode([question], show_progress_bar=False).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    chunks = []
    for text, meta in zip(docs, metas):
        chunks.append(
            {
                "text": text,
                "source": (meta or {}).get("source", "unknown"),
                "page": (meta or {}).get("page", "?"),
            }
        )
    return chunks


def answer_question(question: str, top_k: int = 4) -> dict:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in .env.")

    chunks = retrieve_context(question, top_k=top_k)
    if not chunks:
        return {
            "answer": "No indexed documents found. Run src/ingest.py first.",
            "sources": [],
        }

    context_blocks = "\n\n".join(
        f"[Source: {c['source']}, Page: {c['page']}]\n{c['text']}"
        for c in chunks
    )
    prompt = f"Context:\n{context_blocks}\n\nQuestion:\n{question}"

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config={"system_instruction": SYSTEM_PROMPT, "temperature": 0.2},
    )

    sources = sorted({f"{c['source']} (p. {c['page']})" for c in chunks})
    return {
        "answer": (response.text or "").strip(),
        "sources": sources,
    }


if __name__ == "__main__":
    sample_q = "Summarize the key details from my documents."
    result = answer_question(sample_q)
    print("ANSWER:\n", result["answer"])
    print("\nSOURCES:\n", result["sources"])