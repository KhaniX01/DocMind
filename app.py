"""
DocMind AI - RAG chat with your PDFs
-------------------------------------
Stack : Streamlit  |  Groq (open-source LLMs)  |  FastEmbed (open-source embeddings)
        FAISS (open-source vector DB)  |  SQLite (email/password accounts)
Auth  : Email + password sign up / login, and "Continue with Google" (Streamlit OIDC)
"""

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from datetime import datetime

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader

# ----------------------------------------------------------------------------
# Page config (must be the first Streamlit call)
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="DocMind AI | Chat with your PDFs",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = "users.db"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # open-source, small, fast (384 dims)

# Open-source models hosted on Groq. Names change over time - verify at
# https://console.groq.com/docs/models  (you can always type any model below).
PRESET_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
]

# ----------------------------------------------------------------------------
# Styling (animated gradient, glass cards, responsive)
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3, .hero-title { font-family: 'Sora', sans-serif !important; }

/* Animated gradient background */
.stApp {
    background: linear-gradient(-45deg, #0f0c29, #302b63, #1b1464, #24243e, #0b3d91);
    background-size: 400% 400%;
    animation: bgShift 22s ease infinite;
    color: #f4f4ff;
}
@keyframes bgShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.block-container { padding-top: 2rem; max-width: 1100px; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(15, 12, 41, 0.78);
    backdrop-filter: blur(14px);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}
section[data-testid="stSidebar"] * { color: #ececff; }

/* Hero */
.hero { text-align: center; padding: 1.2rem 0 0.6rem 0; }
.hero-title {
    font-size: clamp(2rem, 5vw, 3.6rem);
    font-weight: 800;
    line-height: 1.1;
    background: linear-gradient(90deg, #00f5d4, #00bbf9, #9b5de5, #f15bb5, #fee440, #00f5d4);
    background-size: 300% 100%;
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: titleFlow 8s linear infinite;
}
@keyframes titleFlow { to { background-position: 300% 0; } }
.hero-sub {
    color: #c9c9ee;
    font-size: clamp(0.95rem, 2vw, 1.15rem);
    margin-top: 0.6rem;
    animation: fadeUp 0.9s ease both;
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* Glass cards */
.glass {
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 18px;
    padding: 1.1rem 1.3rem;
    backdrop-filter: blur(12px);
    box-shadow: 0 10px 34px rgba(0, 0, 0, 0.28);
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
}
.glass:hover {
    transform: translateY(-4px);
    border-color: rgba(0, 245, 212, 0.55);
    box-shadow: 0 16px 40px rgba(0, 187, 249, 0.25);
}
.stat-num { font-family: 'Sora', sans-serif; font-size: 1.9rem; font-weight: 700; color: #00f5d4; }
.stat-label { color: #bdbde6; font-size: 0.85rem; }

.user-chip {
    background: linear-gradient(135deg, rgba(0,245,212,.18), rgba(155,93,229,.22));
    border: 1px solid rgba(255,255,255,.18);
    border-radius: 14px;
    padding: .7rem .9rem;
    margin-bottom: .6rem;
}

/* Buttons */
.stButton > button, .stFormSubmitButton > button, .stLinkButton > a {
    background: linear-gradient(135deg, #00bbf9, #9b5de5, #f15bb5);
    background-size: 200% 200%;
    color: #fff !important;
    border: none;
    border-radius: 12px;
    font-weight: 600;
    padding: 0.55rem 1.2rem;
    transition: transform 0.2s ease, box-shadow 0.2s ease, background-position 0.6s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    transform: translateY(-2px) scale(1.02);
    background-position: 100% 0;
    box-shadow: 0 10px 24px rgba(155, 93, 229, 0.45);
}

/* Inputs */
.stTextInput input, .stTextArea textarea, div[data-baseweb="select"] > div {
    background: rgba(255, 255, 255, 0.09) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 10px !important;
    color: #fff !important;
}
.stTextInput input:focus { border-color: #00f5d4 !important; box-shadow: 0 0 0 2px rgba(0,245,212,.25) !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,.06);
    border-radius: 10px 10px 0 0;
    padding: 8px 20px;
    transition: background .25s ease;
}
.stTabs [data-baseweb="tab"]:hover { background: rgba(255,255,255,.14); }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, #00bbf9, #9b5de5) !important; }

/* File uploader */
section[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,.06);
    border: 2px dashed rgba(0,245,212,.55);
    border-radius: 16px;
    transition: all .25s ease;
}
section[data-testid="stFileUploaderDropzone"]:hover {
    background: rgba(0,245,212,.10);
    border-color: #f15bb5;
}

/* Chat */
div[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 16px;
    padding: .9rem 1rem;
    animation: fadeUp .35s ease both;
}
div[data-testid="stChatInput"] { border-radius: 14px; }

.pill {
    display: inline-block;
    padding: 2px 12px;
    border-radius: 999px;
    font-size: .78rem;
    background: rgba(0,245,212,.16);
    border: 1px solid rgba(0,245,212,.45);
    color: #aefff2;
    margin-right: 6px;
}

/* Responsive */
@media (max-width: 768px) {
    .block-container { padding: 1rem 0.8rem; }
    .glass { padding: .8rem .9rem; border-radius: 14px; }
    .stat-num { font-size: 1.4rem; }
    div[data-testid="stHorizontalBlock"] { gap: .6rem; }
}
@media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Database + password helpers (email / password accounts)
# ----------------------------------------------------------------------------
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS users (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               name TEXT NOT NULL,
               email TEXT UNIQUE NOT NULL,
               salt TEXT NOT NULL,
               pw_hash TEXT NOT NULL,
               created_at TEXT NOT NULL
           )"""
    )
    return conn


def hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode(), bytes.fromhex(salt), 200_000
    ).hex()


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def sign_up(name: str, email: str, password: str, confirm: str):
    name, email = name.strip(), email.strip().lower()
    if len(name) < 2:
        return False, "Enter your full name."
    if not EMAIL_RE.match(email):
        return False, "Enter a valid email address."
    if len(password) < 8:
        return False, "Password must be at least 8 characters."
    if password != confirm:
        return False, "Passwords do not match."
    salt = secrets.token_hex(16)
    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO users (name, email, salt, pw_hash, created_at) VALUES (?,?,?,?,?)",
                (name, email, salt, hash_password(password, salt), datetime.utcnow().isoformat()),
            )
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists. Log in instead."
    return True, "Account created. You can log in now."


def log_in(email: str, password: str):
    email = email.strip().lower()
    with get_db() as conn:
        row = conn.execute(
            "SELECT name, email, salt, pw_hash FROM users WHERE email = ?", (email,)
        ).fetchone()
    if not row:
        return None
    name, mail, salt, pw_hash = row
    if hmac.compare_digest(hash_password(password, salt), pw_hash):
        return {"name": name, "email": mail, "provider": "email"}
    return None


def google_configured() -> bool:
    try:
        return "auth" in st.secrets
    except Exception:
        return False


def current_user():
    """Returns the signed-in user dict (email login or Google login) or None."""
    if st.session_state.get("user"):
        return st.session_state["user"]
    try:
        if st.user.is_logged_in:
            return {
                "name": getattr(st.user, "name", None) or "Google user",
                "email": getattr(st.user, "email", "") or "",
                "provider": "google",
            }
    except Exception:
        pass
    return None


# ----------------------------------------------------------------------------
# Auth screen
# ----------------------------------------------------------------------------
def auth_screen():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-title">DocMind AI</div>
            <div class="hero-sub">Upload a PDF. Ask anything. Get answers grounded in your document.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        tab_login, tab_signup = st.tabs(["Log in", "Sign up"])

        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email", key="li_email", placeholder="you@example.com")
                pw = st.text_input("Password", type="password", key="li_pw")
                submitted = st.form_submit_button("Log in", use_container_width=True)
            if submitted:
                user = log_in(email, pw)
                if user:
                    st.session_state["user"] = user
                    st.rerun()
                else:
                    st.error("Incorrect email or password.")

        with tab_signup:
            with st.form("signup_form"):
                name = st.text_input("Full name", key="su_name")
                email = st.text_input("Email", key="su_email", placeholder="you@example.com")
                pw = st.text_input("Password (min 8 characters)", type="password", key="su_pw")
                pw2 = st.text_input("Confirm password", type="password", key="su_pw2")
                submitted = st.form_submit_button("Create account", use_container_width=True)
            if submitted:
                ok, msg = sign_up(name, email, pw, pw2)
                (st.success if ok else st.error)(msg)

        st.markdown("<div style='text-align:center;margin:.8rem 0 .4rem;color:#bdbde6'>or</div>",
                    unsafe_allow_html=True)
        if google_configured():
            if st.button("Continue with Google", use_container_width=True, key="google_btn"):
                st.login()
        else:
            st.info("Google sign-in is not configured yet. Add the [auth] section to your Streamlit secrets.")
        st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# RAG pipeline: extract -> chunk (token based) -> embed -> FAISS
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model (first run only)...")
def load_embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBED_MODEL_NAME)


@st.cache_resource
def load_tokenizer():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None  # falls back to whitespace tokens


def extract_pdf(file) -> list[dict]:
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": i, "text": text})
    return pages


def chunk_pages(pages: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    enc = load_tokenizer()
    step = max(1, chunk_size - overlap)
    chunks = []
    for p in pages:
        if enc:
            tokens = enc.encode(p["text"])
            for start in range(0, len(tokens), step):
                piece = enc.decode(tokens[start:start + chunk_size]).strip()
                if piece:
                    chunks.append({"text": piece, "page": p["page"]})
                if start + chunk_size >= len(tokens):
                    break
        else:
            words = p["text"].split()
            for start in range(0, len(words), step):
                piece = " ".join(words[start:start + chunk_size]).strip()
                if piece:
                    chunks.append({"text": piece, "page": p["page"]})
                if start + chunk_size >= len(words):
                    break
    return chunks


def build_index(chunks: list[dict], progress=None):
    embedder = load_embedder()
    texts = [c["text"] for c in chunks]
    vectors = []
    batch = 32
    for i in range(0, len(texts), batch):
        vectors.extend(list(embedder.embed(texts[i:i + batch])))
        if progress:
            progress.progress(min(1.0, (i + batch) / len(texts)))
    matrix = np.array(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])  # cosine similarity via inner product
    index.add(matrix)
    return index


def retrieve(question: str, k: int):
    embedder = load_embedder()
    q = np.array(list(embedder.query_embed(question)), dtype="float32")
    faiss.normalize_L2(q)
    k = min(k, st.session_state["index"].ntotal)
    scores, ids = st.session_state["index"].search(q, k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0:
            c = st.session_state["chunks"][idx]
            results.append({**c, "score": float(score)})
    return results


def build_messages(question: str, contexts: list[dict]):
    context_block = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in contexts)
    system = (
        "You are DocMind AI, a careful assistant that answers questions about a PDF. "
        "Use ONLY the context provided. If the answer is not in the context, say you could not "
        "find it in the document. Be clear and well structured, and mention page numbers "
        "like (p. 3) when you use them."
    )
    msgs = [{"role": "system", "content": system}]
    for m in st.session_state["messages"][-6:]:
        msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"})
    return msgs


def resolve_api_key() -> str:
    user_key = st.session_state.get("user_api_key", "").strip()
    if user_key:
        return user_key
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


def strip_think(text: str) -> str:
    """Hide <think>...</think> blocks that some reasoning models emit."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return re.sub(r"<think>.*$", "", text, flags=re.DOTALL).strip()


# ----------------------------------------------------------------------------
# Main app
# ----------------------------------------------------------------------------
def main_app(user: dict):
    for key, default in {
        "messages": [], "index": None, "chunks": [], "doc_name": None,
        "pages": 0, "user_api_key": "",
    }.items():
        st.session_state.setdefault(key, default)

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.markdown(
            f"""<div class="user-chip"><b>{user['name']}</b><br>
            <span style="font-size:.8rem;color:#bdbde6">{user['email']}</span></div>""",
            unsafe_allow_html=True,
        )
        st.markdown("### Model settings")
        preset = st.selectbox("Choose a Groq model", PRESET_MODELS, index=0)
        custom_model = st.text_input(
            "Or type a model name",
            placeholder="e.g. llama-3.3-70b-versatile",
            help="Leave empty to use the model selected above.",
        )
        model_name = custom_model.strip() or preset

        st.text_input(
            "Your Groq API key",
            type="password",
            key="user_api_key",
            placeholder="gsk_...",
            help="Optional. If the default key fails or hits its limit, paste your own key here "
                 "(free at console.groq.com).",
        )
        temperature = st.slider("Creativity (temperature)", 0.0, 1.0, 0.2, 0.05)

        st.markdown("### Retrieval settings")
        top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 4)
        chunk_size = st.slider("Chunk size (tokens)", 150, 800, 400, 50)
        overlap = st.slider("Chunk overlap (tokens)", 0, 200, 60, 10)

        st.divider()
        if st.button("Clear chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()
        if st.button("Log out", use_container_width=True):
            provider = user.get("provider")
            for k in ["user", "messages", "index", "chunks", "doc_name", "pages"]:
                st.session_state.pop(k, None)
            if provider == "google":
                st.logout()
            else:
                st.rerun()

    # ---------------- Header ----------------
    first = user["name"].split()[0] if user["name"] else "there"
    st.markdown(
        f"""<div class="hero">
              <div class="hero-title">Hi {first}, let's read your PDF</div>
              <div class="hero-sub">Model in use: <span class="pill">{model_name}</span>
              <span class="pill">FAISS + {EMBED_MODEL_NAME.split('/')[-1]}</span></div>
            </div>""",
        unsafe_allow_html=True,
    )
    st.write("")

    # ---------------- Upload + indexing ----------------
    uploaded = st.file_uploader("Drop a PDF here", type=["pdf"], label_visibility="collapsed")
    if uploaded and uploaded.name != st.session_state["doc_name"]:
        try:
            with st.status("Processing your document...", expanded=True) as status:
                st.write("Extracting text from PDF")
                pages = extract_pdf(uploaded)
                if not pages:
                    status.update(label="No readable text found", state="error")
                    st.error("This PDF has no extractable text (it may be a scanned image). "
                             "Try a text-based PDF or run OCR first.")
                    st.stop()
                st.write("Splitting into token-based chunks")
                chunks = chunk_pages(pages, chunk_size, overlap)
                st.write(f"Creating embeddings for {len(chunks)} chunks")
                bar = st.progress(0.0)
                index = build_index(chunks, bar)
                st.session_state.update(
                    index=index, chunks=chunks, doc_name=uploaded.name,
                    pages=len(pages), messages=[],
                )
                status.update(label="Document ready", state="complete", expanded=False)
        except Exception as e:
            st.error(f"Could not process the PDF: {e}")
            st.stop()

    if st.session_state["index"] is None:
        st.markdown(
            """<div class="glass" style="text-align:center">
               <b>No document yet</b><br>
               <span style="color:#bdbde6">Upload a PDF above and ask your first question.</span></div>""",
            unsafe_allow_html=True,
        )
        return

    c1, c2, c3 = st.columns(3)
    for col, num, label in [
        (c1, st.session_state["pages"], "Pages read"),
        (c2, len(st.session_state["chunks"]), "Chunks in FAISS"),
        (c3, st.session_state["doc_name"][:22], "Active document"),
    ]:
        col.markdown(
            f'<div class="glass"><div class="stat-num">{num}</div>'
            f'<div class="stat-label">{label}</div></div>',
            unsafe_allow_html=True,
        )
    st.write("")

    # ---------------- Chat ----------------
    for m in st.session_state["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                with st.expander("Sources used"):
                    for s in m["sources"]:
                        st.markdown(f"**Page {s['page']}** (match {s['score']:.2f})")
                        st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))

    question = st.chat_input("Ask a question about your document")
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)

    api_key = resolve_api_key()
    if not api_key:
        st.error("No Groq API key found. Paste your key in the sidebar to continue.")
        return

    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            contexts = retrieve(question, top_k)
            client = Groq(api_key=api_key)
            stream = client.chat.completions.create(
                model=model_name,
                messages=build_messages(question, contexts),
                temperature=temperature,
                max_tokens=1500,
                stream=True,
            )
            answer = ""
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                answer += delta
                placeholder.markdown(strip_think(answer) + "▌")
            answer = strip_think(answer) or "I could not generate an answer."
            placeholder.markdown(answer)
            with st.expander("Sources used"):
                for s in contexts:
                    st.markdown(f"**Page {s['page']}** (match {s['score']:.2f})")
                    st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))
            st.session_state["messages"].append({"role": "user", "content": question})
            st.session_state["messages"].append(
                {"role": "assistant", "content": answer, "sources": contexts}
            )
        except Exception as e:
            msg = str(e)
            low = msg.lower()
            if "401" in msg or "invalid api key" in low or "authentication" in low:
                placeholder.error("The API key was rejected. Paste a valid Groq key in the sidebar.")
            elif "429" in msg or "rate limit" in low:
                placeholder.error("Rate limit reached. Wait a moment or use your own API key in the sidebar.")
            elif "model" in low and ("not found" in low or "decommissioned" in low or "does not exist" in low):
                placeholder.error(f"Model '{model_name}' is not available. Pick another model in the sidebar.")
            else:
                placeholder.error(f"Something went wrong: {msg}")


# ----------------------------------------------------------------------------
# Router
# ----------------------------------------------------------------------------
user = current_user()
if user:
    main_app(user)
else:
    auth_screen()
