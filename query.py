import os
import pickle
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import faiss
import google.generativeai as genai
from typing import List

# --- Load environment variables ---
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
INDEX_PATH = os.getenv("INDEX_PATH", "index.faiss")
METADATA_PATH = os.getenv("METADATA_PATH", "index_meta.pkl")
K = int(os.getenv("TOP_K", 4))

# --- Initialize Gemini + Sentence Transformer ---
genai.configure(api_key=GEMINI_API_KEY)
embed_model = SentenceTransformer(EMBEDDING_MODEL)

# --- Load FAISS index and metadata ---
def load_index(index_path=INDEX_PATH, meta_path=METADATA_PATH):
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return index, meta["texts"], meta["metas"]

# --- Embed query text ---
def embed_query(text: str):
    emb = embed_model.encode([text], convert_to_numpy=True)
    faiss.normalize_L2(emb)
    return emb

# --- Retrieve top-k similar docs ---
def retrieve(query: str, top_k=K):
    index, texts, metas = load_index()
    q_emb = embed_query(query)
    D, I = index.search(q_emb, top_k)
    scores = D[0].tolist()
    idxs = I[0].tolist()
    results = []
    for score, idx in zip(scores, idxs):
        if idx < 0:
            continue
        results.append({
            "score": float(score),
            "text": texts[idx],
            "meta": metas[idx]
        })
    return results

# --- Create prompt with citations ---
def assemble_prompt(query: str, docs: List[dict]):
    context_parts = []
    sources = []
    for i, d in enumerate(docs):
        tag = f"[source-{i} | {d['meta'].get('doc_id')} | page:{d['meta'].get('page')}]"
        context_parts.append(f"{tag}\n{d['text']}")
        sources.append(tag)
    context = "\n\n---\n\n".join(context_parts)
    prompt = f"""You are an assistant that answers user questions based ONLY on the provided context. 
If the answer is not contained in the context, say "I don't know." Be concise and cite the source tags inline.

Context:
{context}

Question:
{query}

Answer (include citations like [source-0] inline):"""
    return prompt, sources

# --- Call Gemini Chat API ---
import ollama

def call_local_llm(prompt: str, model="llama3"):
    response = ollama.chat(model=model, messages=[
        {"role": "system", "content": "You are a helpful assistant that answers using only the provided context and cites sources."},
        {"role": "user", "content": prompt}
    ])
    return response['message']['content']



# --- Answer user query ---
def answer_query(query: str, top_k=K):
    docs = retrieve(query, top_k=top_k)
    if not docs:
        return {"answer": "No documents indexed. Please ingest PDFs first.", "docs": []}
    prompt, sources = assemble_prompt(query, docs)
    ans = call_local_llm(prompt)

    return {"answer": ans, "docs": docs}
