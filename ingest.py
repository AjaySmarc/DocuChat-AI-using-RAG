# ingest.py
import os
import pickle
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import faiss
from PyPDF2 import PdfReader
from tqdm import tqdm

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
INDEX_PATH = os.getenv("INDEX_PATH", "index.faiss")
METADATA_PATH = os.getenv("METADATA_PATH", "index_meta.pkl")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))

model = SentenceTransformer(EMBEDDING_MODEL)

def extract_text_from_pdf(path):
    reader = PdfReader(path)
    texts = []
    for i, page in enumerate(reader.pages):
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        texts.append({"page": i+1, "text": txt})
    return texts

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def ingest_pdf(path, doc_id=None):
    doc_id = doc_id or os.path.basename(path)
    pages = extract_text_from_pdf(path)
    docs = []
    for p in pages:
        page_num = p["page"]
        full_text = p["text"].replace("\n", " ").strip()
        if not full_text:
            continue
        chunks = chunk_text(full_text)
        for i, c in enumerate(chunks):
            meta = {
                "doc_id": doc_id,
                "page": page_num,
                "chunk_index": i
            }
            docs.append((c, meta))
    return docs

def build_faiss_index(docs, index_path=INDEX_PATH, meta_path=METADATA_PATH):
    # docs: list of tuples (text, metadata)
    texts = [d[0] for d in docs]
    metas = [d[1] for d in docs]

    # Compute embeddings
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity via normalized vectors (we'll normalize)
    # normalize embeddings to use inner product as cosine
    faiss.normalize_L2(embeddings)

    index.add(embeddings)

    # Persist index and metadata
    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump({"texts": texts, "metas": metas}, f)

    print(f"Saved FAISS index to {index_path} and metadata to {meta_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to PDF file (or folder)")
    parser.add_argument("--output_index", default=INDEX_PATH)
    args = parser.parse_args()

    pdf_path = args.pdf
    all_docs = []
    if os.path.isdir(pdf_path):
        for fname in os.listdir(pdf_path):
            if fname.lower().endswith(".pdf"):
                path = os.path.join(pdf_path, fname)
                print("Ingesting", path)
                docs = ingest_pdf(path, doc_id=fname)
                all_docs.extend(docs)
    else:
        all_docs = ingest_pdf(pdf_path, doc_id=os.path.basename(pdf_path))

    if not all_docs:
        print("No text extracted. Check PDF and try again.")
        exit(1)

    build_faiss_index(all_docs, index_path=args.output_index)

