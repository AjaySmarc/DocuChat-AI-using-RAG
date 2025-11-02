
import streamlit as st
import os
import tempfile
import base64
from dotenv import load_dotenv
from ingest import ingest_pdf, build_faiss_index
from query import answer_query

load_dotenv()

# ---- PAGE CONFIG ----
st.set_page_config(page_title="📚 RAG — Chat with your PDFs", layout="wide")

# ---- STICKY HEADER ----
st.markdown("""
    <style>
    .block-container {padding-top: 0rem;}
    header {visibility: hidden;}
    .pdf-card {border: 1px solid #ddd; border-radius: 10px; padding: 8px; margin-bottom: 6px;}
    .pdf-card:hover {background-color: #f5f5f5;}
    .close-btn {color: red; float: right; cursor: pointer; font-weight: bold;}
    iframe {border: none; width: 100%; height: 80vh;}
    </style>
""", unsafe_allow_html=True)

st.markdown("### 📚 DOCUCHAT AI — Chat with your PDFs using RAG")

# ---- SESSION STATE ----
if "pdfs" not in st.session_state:
    st.session_state.pdfs = []
if "selected_pdf" not in st.session_state:
    st.session_state.selected_pdf = None

# ---- LAYOUT ----
col1, col2, col3 = st.columns([1.2, 2.5, 1.8])

# ==============================
# LEFT: PDF MANAGEMENT PANEL
# ==============================
with col1:
    st.markdown("#### 📂 PDF Manager")
    uploaded = st.file_uploader("Upload PDFs", accept_multiple_files=True, type=["pdf"], label_visibility="collapsed")

    if uploaded:
        for f in uploaded:
            if f.name not in [x["name"] for x in st.session_state.pdfs]:
                tmpdir = tempfile.mkdtemp()
                path = os.path.join(tmpdir, f.name)
                with open(path, "wb") as out:
                    out.write(f.getbuffer())
                st.session_state.pdfs.append({"name": f.name, "path": path})

    if st.button("Ingest All PDFs", use_container_width=True):
        if not st.session_state.pdfs:
            st.error("Upload at least one PDF.")
        else:
            all_docs = []
            for pdf in st.session_state.pdfs:
                docs = ingest_pdf(pdf["path"], doc_id=pdf["name"])
                all_docs.extend(docs)
            if all_docs:
                build_faiss_index(all_docs, index_path=os.getenv("INDEX_PATH", "index.faiss"))
                st.success("✅ Index built successfully!")

    st.markdown("---")

    for pdf in st.session_state.pdfs:
        c1, c2 = st.columns([0.8, 0.2])
        with c1:
            if st.button(pdf["name"], key=f"select_{pdf['name']}", use_container_width=True):
                st.session_state.selected_pdf = pdf
        with c2:
            if st.button("❌", key=f"del_{pdf['name']}"):
                st.session_state.pdfs = [p for p in st.session_state.pdfs if p["name"] != pdf["name"]]
                if st.session_state.selected_pdf and st.session_state.selected_pdf["name"] == pdf["name"]:
                    st.session_state.selected_pdf = None
                st.rerun()


# ==============================
# MIDDLE: PDF PREVIEW AREA
# ==============================
with col2:
    st.markdown("#### 📄 PDF Preview")
    if st.session_state.selected_pdf:
        pdf_path = st.session_state.selected_pdf["path"]
        with open(pdf_path, "rb") as f:
            base64_pdf = base64.b64encode(f.read()).decode("utf-8")
        pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="700"></iframe>'
        st.markdown(pdf_display, unsafe_allow_html=True)
    else:
        st.info("Select a PDF from the left to preview here.")

# ==============================
# RIGHT: ASSISTANT CHAT
# ==============================
with col3:
    st.markdown("#### 🤖 Assistant")
    query = st.text_input("Ask something about your PDFs:")
    top_k = st.slider("Number of retrieval chunks", 1, 8, 4)

    if st.button("Ask", use_container_width=True):
        if not query.strip():
            st.error("Please enter a question.")
        else:
            with st.spinner("Generating answer..."):
                out = answer_query(query, top_k=top_k)
                st.success("✅ Answer generated")
                st.markdown(f"**Answer:** {out['answer']}")
                st.markdown("---")
                st.markdown("**Retrieved Sources:**")
                for i, d in enumerate(out["docs"]):
                    meta = d["meta"]
                    st.markdown(f"- **{meta.get('doc_id')}** (page {meta.get('page')}) — score: {d['score']:.3f}")
                    st.write(d["text"][:300] + ("..." if len(d["text"]) > 300 else ""))

