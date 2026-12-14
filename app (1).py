import os
import hashlib
from typing import List, Dict, Tuple

import faiss
import numpy as np
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq


# ----------------------------- Page setup -----------------------------
st.set_page_config(
    page_title="KhaniX • Chat with PDF",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --ink:#eef2ff; --muted:#aab4d0; --panel:#151d35; --line:rgba(255,255,255,.10); }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp {
        background:
          radial-gradient(circle at 12% 8%, rgba(124,58,237,.22), transparent 28%),
          radial-gradient(circle at 90% 15%, rgba(6,182,212,.18), transparent 26%),
          linear-gradient(135deg,#090e1d 0%,#10172b 52%,#0b1223 100%);
        color:var(--ink);
    }
    [data-testid="stSidebar"] {
        background:linear-gradient(180deg,#111a31 0%,#0c1428 100%);
        border-right:1px solid var(--line);
    }
    .hero {
        padding:1.6rem 1.8rem; border:1px solid var(--line); border-radius:24px;
        background:linear-gradient(120deg,rgba(124,58,237,.24),rgba(6,182,212,.12));
        box-shadow:0 18px 60px rgba(0,0,0,.22); margin-bottom:1.2rem;
        animation:rise .65s ease both;
    }
    .hero h1 {font-family:'Space Grotesk',sans-serif; font-size:clamp(2rem,4vw,3.2rem); margin:0; color:#fff;}
    .hero p {color:#c5cee5; margin:.45rem 0 0 0; font-size:1rem;}
    .eyebrow {color:#67e8f9; font-weight:800; letter-spacing:.15em; text-transform:uppercase; font-size:.72rem;}
    .panel {
        padding:1rem 1.1rem; border-radius:18px; border:1px solid var(--line);
        background:rgba(21,29,53,.78); margin:.4rem 0 1rem 0;
    }
    .metric {font-size:1.55rem; font-weight:800; color:#fff;}
    .muted {color:var(--muted); font-size:.88rem;}
    .stButton>button, .stDownloadButton>button {
        border:0; border-radius:12px; font-weight:700; color:white;
        background:linear-gradient(100deg,#7c3aed,#0891b2);
        transition:transform .18s ease, filter .18s ease; min-height:2.8rem;
    }
    .stButton>button:hover, .stDownloadButton>button:hover {transform:translateY(-2px);filter:brightness(1.12);}
    .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] {
        border-radius:11px !important;
    }
    .stChatMessage {border:1px solid var(--line); border-radius:16px; background:rgba(21,29,53,.58);}
    div[data-testid="stFileUploader"] {
        border:1px dashed rgba(103,232,249,.5); border-radius:16px; padding:.5rem;
        background:rgba(8,145,178,.06);
    }
    @keyframes rise {from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
    @media (max-width:700px) {
        .hero {padding:1.2rem;border-radius:18px}
        .hero h1 {font-size:2rem}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Configuration -----------------------------
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@st.cache_resource(show_spinner="Loading the embedding model (first run may take a minute)...")
def load_embedding_model(model_name: str):
    return SentenceTransformer(model_name)


def extract_pdf_text(pdf_file) -> Tuple[str, int]:
    reader = PdfReader(pdf_file)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {page_number}]\n{text}")
    return "\n\n".join(pages), len(reader.pages)


def split_into_chunks(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Simple word-window chunking. The embedding model performs its own tokenization."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_size]).strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(words):
            break
    return chunks


def build_faiss_index(chunks: List[str], embedder):
    vectors = embedder.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])  # cosine similarity for normalized vectors
    index.add(vectors)
    return index


def retrieve(question: str, index, chunks: List[str], embedder, top_k: int = 4):
    query_vector = embedder.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, ids = index.search(query_vector, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0:
            results.append((chunks[int(idx)], float(score)))
    return results


def ask_groq(api_key: str, model_name: str, question: str, retrieved_chunks):
    client = Groq(api_key=api_key)
    context = "\n\n---\n\n".join(
        f"Context {i + 1} (similarity {score:.3f}):\n{chunk}"
        for i, (chunk, score) in enumerate(retrieved_chunks)
    )
    system_prompt = (
        "You are a careful document question-answering assistant. "
        "Answer using only the supplied document context. "
        "If the context does not contain the answer, say that the uploaded document "
        "does not provide enough information. Do not invent facts. "
        "When useful, refer to page markers such as [Page 3]."
    )
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION:\n{question}"},
        ],
        temperature=0.2,
        max_tokens=1200,
    )
    return response.choices[0].message.content or "The model returned an empty response."


# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown("## ⚙️ Workspace settings")
    st.caption("Bring your own Groq API key or use a configured deployment secret.")
    secret_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
    api_key = st.text_input(
        "Groq API key",
        value="",
        type="password",
        placeholder="gsk_...",
        help="Your key stays in this Streamlit session. Do not commit API keys to GitHub.",
    )
    effective_api_key = api_key.strip() or secret_key.strip()
    if effective_api_key:
        st.success("API key available")
    else:
        st.warning("Add a Groq API key to start chatting.")

    model_name = st.text_input(
        "Groq model name",
        value=DEFAULT_MODEL,
        help="Enter a model ID supported by your Groq account. You can change this without editing code.",
    ).strip() or DEFAULT_MODEL

    st.markdown("---")
    st.markdown("### Retrieval settings")
    chunk_size = st.slider("Chunk size (words)", 300, 1400, 900, 50)
    overlap = st.slider("Chunk overlap (words)", 0, 300, 150, 25)
    top_k = st.slider("Retrieved chunks", 1, 8, 4)
    st.caption("Embedding model")
    st.code(DEFAULT_EMBEDDING_MODEL, language="text")
    st.caption("Vector index: FAISS (in-memory, per session)")

    if st.button("🧹 Clear document & chat", use_container_width=True):
        for key in ("doc_hash", "doc_name", "chunks", "faiss_index", "page_count", "messages", "doc_text"):
            st.session_state.pop(key, None)
        st.rerun()

# ----------------------------- Main UI -----------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Retrieval-Augmented Generation • PDF workspace</div>
      <h1>Chat with your documents.</h1>
      <p>Upload a PDF, build a semantic search index, and ask grounded questions with an open-model-powered Groq endpoint.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.35, 1], gap="large")
with left:
    st.markdown("### 01 · Upload your knowledge")
    uploaded_file = st.file_uploader("Choose a PDF document", type=["pdf"], help="Text-based PDFs work best. Scanned PDFs need OCR before text can be extracted.")
with right:
    st.markdown("### 02 · How it works")
    st.markdown(
        """
        <div class="panel">
          <div>📄 <b>Extract</b> — read text and page markers</div><br>
          <div>✂️ <b>Chunk</b> — split text with overlap</div><br>
          <div>🧠 <b>Embed</b> — Sentence Transformers</div><br>
          <div>🗂️ <b>Index</b> — FAISS similarity search</div><br>
          <div>💬 <b>Generate</b> — Groq chat completion</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    current_hash = hashlib.sha256(file_bytes + f"|{chunk_size}|{overlap}".encode("utf-8")).hexdigest()
    if st.session_state.get("doc_hash") != current_hash:
        try:
            with st.spinner("Extracting PDF and preparing your searchable knowledge base..."):
                raw_text, page_count = extract_pdf_text(uploaded_file)
                if not raw_text.strip():
                    st.error("No selectable text was found. This may be a scanned PDF; run OCR first and upload the searchable PDF.")
                    st.stop()
                chunks = split_into_chunks(raw_text, chunk_size, overlap)
                if not chunks:
                    st.error("No text chunks could be created from this PDF.")
                    st.stop()
                embedder = load_embedding_model(DEFAULT_EMBEDDING_MODEL)
                index = build_faiss_index(chunks, embedder)
                st.session_state.doc_hash = current_hash
                st.session_state.doc_name = uploaded_file.name
                st.session_state.doc_text = raw_text
                st.session_state.page_count = page_count
                st.session_state.chunks = chunks
                st.session_state.faiss_index = index
                st.session_state.messages = []
            st.success(f"Indexed **{uploaded_file.name}** successfully.")
        except Exception as exc:
            st.error(f"Could not process this PDF: {exc}")
            st.stop()

if st.session_state.get("faiss_index") is not None:
    st.markdown("### Your indexed document")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f'<div class="panel"><div class="metric">{st.session_state.page_count}</div><div class="muted">PDF pages</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="panel"><div class="metric">{len(st.session_state.chunks)}</div><div class="muted">Text chunks</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="panel"><div class="metric">FAISS</div><div class="muted">Vector index</div></div>', unsafe_allow_html=True)

    st.markdown("### 03 · Ask your PDF")
    for message in st.session_state.get("messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Retrieved source passages"):
                    for i, (chunk, score) in enumerate(message["sources"], start=1):
                        st.markdown(f"**Passage {i} · similarity {score:.3f}**")
                        st.write(chunk)

    prompt = st.chat_input("Ask a question about the uploaded document...")
    if prompt:
        if not effective_api_key:
            st.warning("Enter your Groq API key in the sidebar, or configure GROQ_API_KEY in Streamlit secrets.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            try:
                with st.chat_message("assistant"):
                    with st.spinner("Searching the document and generating an answer..."):
                        embedder = load_embedding_model(DEFAULT_EMBEDDING_MODEL)
                        sources = retrieve(
                            prompt,
                            st.session_state.faiss_index,
                            st.session_state.chunks,
                            embedder,
                            top_k,
                        )
                        answer = ask_groq(effective_api_key, model_name, prompt, sources)
                    st.markdown(answer)
                    with st.expander("Retrieved source passages"):
                        for i, (chunk, score) in enumerate(sources, start=1):
                            st.markdown(f"**Passage {i} · similarity {score:.3f}**")
                            st.write(chunk)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as exc:
                st.error(f"Request failed: {exc}")
                st.info("Check that your Groq API key is valid, the model ID is available to your account, and you have remaining API quota.")
else:
    st.info("Upload a PDF to create your searchable knowledge base. Your document index is kept in the active app session.")
    st.markdown(
        """
        <div class="panel muted">
        <b>Privacy note:</b> PDF text and embeddings are processed by this app instance. Retrieved text is sent to Groq
        when you ask a question. Avoid uploading confidential documents unless you are comfortable with that data flow.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.caption("Built with Streamlit • Sentence Transformers • FAISS • Groq. The FAISS index is in-memory and is not permanently saved.")
