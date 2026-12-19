import os
from pathlib import Path
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "personal_docs"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def extract_pages(file_path: Path) -> list[tuple[int, str]]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages
    if suffix in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        return [(1, text)] if text else []
    return []


def chunk_text(text: str, size: int = 700, overlap: int = 120) -> list[str]:
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + size, text_len)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == text_len:
            break
        start = max(end - overlap, start + 1)
    return chunks


def ingest_documents() -> int:
    DATA_DIR.mkdir(exist_ok=True)
    files = [
        p for p in DATA_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}
    ]
    if not files:
        print("No PDF, TXT, or MD files found in data/.")
        return 0

    model = SentenceTransformer(EMBED_MODEL_NAME)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    ids, documents, metadatas = [], [], []
    for file_path in files:
        rel_name = str(file_path.relative_to(DATA_DIR))
        for page_num, text in extract_pages(file_path):
            for chunk_idx, chunk in enumerate(chunk_text(text)):
                doc_id = f"{rel_name}::p{page_num}::c{chunk_idx}"
                ids.append(doc_id)
                documents.append(chunk)
                metadatas.append({"source": rel_name, "page": page_num})

    if not ids:
        print("No extractable text found in the provided files.")
        return 0

    embeddings = model.encode(documents, show_progress_bar=False).tolist()
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"Done: indexed {len(ids)} chunks from {len(files)} files into '{COLLECTION_NAME}'.")
    return len(ids)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    ingest_documents()