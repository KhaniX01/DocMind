    st.markdown("## ⚙️ Workspace settings")
    st.caption("Signed in with Google. Add a Groq key below to use the language model.")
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
