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

# ----------------------------- Google authentication -----------------------------
# Streamlit native OIDC login supports Google. A first successful Google login
# automatically creates the user's identity for this app; no separate password
# signup or user database is required.
login_state = getattr(st.user, "is_logged_in", None)

if login_state is None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">KhaniX DocMind · Secure access</div>
          <h1>Sign in to your knowledge workspace.</h1>
          <p>Continue with your Google account to upload PDFs and chat with your documents.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error("Google sign-in is not configured yet.")
    st.markdown(
