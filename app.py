"""Run: streamlit run app.py"""
import streamlit as st
from pathlib import Path
import config
from ingest import ingest_pdf
from rag import retrieve, stream_answer

st.set_page_config(page_title="PDF Q&A", page_icon="📄", layout="wide")

# ---------------------------------------------------------------------------
# Sky-blue theme — every color is explicit (never inherited from browser/
# Streamlit dark mode), so text is always readable regardless of the user's
# system theme.
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: #F0F9FF;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0EA5E9 0%, #0284C7 100%);
}
section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}
section[data-testid="stSidebar"] .stButton>button {
    background: #FFFFFF !important;
    color: #0284C7 !important;
    border: none;
    border-radius: 10px;
    font-weight: 600;
}
section[data-testid="stSidebar"] .stButton>button:hover {
    background: #E0F2FE !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,0.12);
}

.hero {
    background: linear-gradient(90deg, #38BDF8, #0284C7);
    padding: 24px 28px;
    border-radius: 16px;
    margin-bottom: 20px;
    box-shadow: 0 4px 14px rgba(2,132,199,0.25);
}
.hero h1 { color: #FFFFFF; margin: 0; font-size: 30px; }
.hero p  { color: #E0F2FE; margin: 6px 0 0 0; font-size: 15px; }

.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp p, .stApp label, .stApp span, .stApp div {
    color: #0F172A;
}

/* Suggestion buttons (main area) */
.stApp .stButton>button {
    border-radius: 10px;
    border: 1.5px solid #7DD3FC !important;
    background: #FFFFFF !important;
    color: #0369A1 !important;
    font-weight: 600;
}
.stApp .stButton>button:hover {
    background: #38BDF8 !important;
    color: #FFFFFF !important;
    border-color: #38BDF8 !important;
}
section[data-testid="stSidebar"] .stButton>button:hover {
    color: #0284C7 !important;
}

/* --- Chat bubbles: fully explicit colors, no theme inheritance --- */
div[data-testid="stChatMessage"] {
    background: #FFFFFF !important;
    border: 1px solid #BAE6FD;
    border-radius: 14px !important;
    padding: 6px 10px;
    margin-bottom: 10px;
    box-shadow: 0 1px 4px rgba(2,132,199,0.08);
}
div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] span,
div[data-testid="stChatMessage"] div,
div[data-testid="stChatMessage"] li {
    color: #0F172A !important;
}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
    background: #E0F2FE !important;
}

/* Sources expander */
div[data-testid="stExpander"] {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}
div[data-testid="stExpander"] p,
div[data-testid="stExpander"] span,
div[data-testid="stExpander"] div {
    color: #0F172A !important;
}

/* Chat input box */
div[data-testid="stChatInput"] {
    background: #FFFFFF !important;
    border: 1.5px solid #38BDF8 !important;
    border-radius: 14px !important;
}
div[data-testid="stChatInput"] textarea {
    color: #0F172A !important;
}

.badge {
    display: inline-block;
    background: rgba(255,255,255,0.2);
    color: #FFFFFF !important;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    margin-right: 6px;
    margin-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Suggested demo questions — edit this list for your own PDF
# ---------------------------------------------------------------------------
SUGGESTED_QUESTIONS = [
    "Summarize this document in 3 lines",
    "Tell me the history of AI in short in one line each",
    "What is the difference between AI, ML and Deep Learning?",
    "What are the types of machine learning?",
    "What is Retrieval-Augmented Generation (RAG)?",
    "What are common ways to reduce overfitting?",
]

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📄 PDF RAG")
    st.caption("Local & free — powered by Hugging Face")
    st.divider()

    st.markdown("### 📤 Add PDFs")
    files = st.file_uploader("Upload", type="pdf", accept_multiple_files=True, label_visibility="collapsed")
    if files and st.button("⬆️  Ingest", use_container_width=True):
        config.PDF_DIR.mkdir(parents=True, exist_ok=True)
        for f in files:
            path = config.PDF_DIR / f.name
            path.write_bytes(f.getbuffer())
            with st.spinner(f"Indexing {f.name}..."):
                n = ingest_pdf(Path(path))
            st.success(f"{f.name}: {n} chunks")

    st.divider()
    st.markdown("### ⚙️ Model")
    st.markdown(f'<span class="badge">🧠 {config.LLM_MODEL.split("/")[-1]}</span>', unsafe_allow_html=True)
    st.markdown(f'<span class="badge">🔎 top-{config.TOP_K}</span>', unsafe_allow_html=True)
    st.caption("First question is slow — the model downloads and loads into memory.")

    st.divider()
    if st.button("🗑️  Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>💬 Ask Your PDFs Anything</h1>
    <p>Upload a document, click Ingest, then ask a question or tap a suggestion below.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Suggested question buttons
# ---------------------------------------------------------------------------
st.markdown("##### ✨ Try one of these")
cols = st.columns(3)
for i, q in enumerate(SUGGESTED_QUESTIONS):
    with cols[i % 3]:
        if st.button(q, key=f"suggest_{i}", use_container_width=True):
            st.session_state.pending_question = q

st.divider()

# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------
for role, text, hits in st.session_state.history:
    avatar = "🧑" if role == "user" else "🤖"
    with st.chat_message(role, avatar=avatar):
        st.markdown(text)
        if hits:
            with st.expander("📚 Sources"):
                for h in hits:
                    st.markdown(f"**{h['source']}, p.{h['page']}**")
                    st.caption(h["text"])

# ---------------------------------------------------------------------------
# Input (typed or from a suggestion button)
# ---------------------------------------------------------------------------
typed_q = st.chat_input("Ask a question about your PDFs")
q = st.session_state.pending_question or typed_q
st.session_state.pending_question = None

if q:
    with st.chat_message("user", avatar="🧑"):
        st.markdown(q)
    st.session_state.history.append(("user", q, None))

    hits = retrieve(q)
    with st.chat_message("assistant", avatar="🤖"):
        if not hits:
            reply = "No documents ingested yet. Upload a PDF and click Ingest."
            st.markdown(reply)
        else:
            try:
                reply = st.write_stream(stream_answer(q, hits))
            except Exception as e:
                reply = f"Model error: {e}"
                st.error(reply)
            with st.expander("📚 Sources"):
                for h in hits:
                    st.markdown(f"**{h['source']}, p.{h['page']}**")
                    st.caption(h["text"])
    st.session_state.history.append(("assistant", reply, hits))