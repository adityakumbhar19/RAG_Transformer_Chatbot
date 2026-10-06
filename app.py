"""Run: streamlit run app.py"""
import streamlit as st
from pathlib import Path
import config
from ingest import ingest_pdf
from rag import retrieve, stream_answer

st.set_page_config(page_title="RAG", page_icon="📄", layout="wide")

# ---------------------------------------------------------------------------
# ChatGPT-style dark theme — colors match ChatGPT's actual palette:
#   #202123  sidebar / darkest panel
#   #343541  main chat background
#   #444654  assistant message background (slightly lighter stripe)
#   #40414F  input box background
#   #10A37F  accent green (ChatGPT's signature color)
#   #ECECF1  primary text (off-white)
#   #8E8EA0  secondary/muted text
# Every color is explicit so nothing depends on the browser's theme.
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: #343541;
}
section[data-testid="stSidebar"] {
    background: #202123;
    border-right: 1px solid #4D4D4F;
}
section[data-testid="stSidebar"] * {
    color: #ECECF1 !important;
}
section[data-testid="stSidebar"] .stButton>button {
    background: #10A37F !important;
    color: #FFFFFF !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}
section[data-testid="stSidebar"] .stButton>button:hover {
    background: #0E8F6F !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #2A2B32;
    border: 1px dashed #565869;
}
section[data-testid="stSidebar"] hr {
    border-color: #4D4D4F;
}

/* Hero header */
.hero {
    background: #444654;
    padding: 24px 28px;
    border-radius: 12px;
    margin-bottom: 20px;
    border: 1px solid #565869;
}
.hero h1 { color: #ECECF1; margin: 0; font-size: 28px; }
.hero p  { color: #ACACBE; margin: 6px 0 0 0; font-size: 15px; }

/* Default text everywhere in main area */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp p, .stApp label, .stApp span, .stApp div {
    color: #ECECF1;
}

/* Suggestion buttons (main area) */
.stApp .stButton>button {
    border-radius: 8px;
    border: 1px solid #565869 !important;
    background: #40414F !important;
    color: #ECECF1 !important;
    font-weight: 500;
}
.stApp .stButton>button:hover {
    background: #10A37F !important;
    border-color: #10A37F !important;
    color: #FFFFFF !important;
}

/* --- Chat bubbles, ChatGPT-style: alternating stripes, full width --- */
div[data-testid="stChatMessage"] {
    background: #343541 !important;
    border: none !important;
    border-bottom: 1px solid #4D4D4F;
    border-radius: 0 !important;
    padding: 14px 10px;
    margin-bottom: 0;
}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
    background: #444654 !important;
}
div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] span,
div[data-testid="stChatMessage"] div,
div[data-testid="stChatMessage"] li {
    color: #ECECF1 !important;
}

/* Sources expander */
div[data-testid="stExpander"] {
    background: #2A2B32;
    border: 1px solid #565869;
    border-radius: 8px;
}
div[data-testid="stExpander"] p,
div[data-testid="stExpander"] span,
div[data-testid="stExpander"] div {
    color: #D1D5DB !important;
}
div[data-testid="stExpander"] summary {
    color: #ECECF1 !important;
}

/* Chat input box */
div[data-testid="stChatInput"] {
    background: #40414F !important;
    border: 1px solid #565869 !important;
    border-radius: 12px !important;
}
div[data-testid="stChatInput"] textarea {
    color: #ECECF1 !important;
}
div[data-testid="stChatInput"] textarea::placeholder {
    color: #8E8EA0 !important;
}

.badge {
    display: inline-block;
    background: #2A2B32;
    color: #10A37F !important;
    border: 1px solid #10A37F;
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
    st.markdown("## 📄")
    st.caption("RAG using Hugging Face Models, ChromaDB, and Streamlit")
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
    <h1>💬 RAG based Chat Bot</h1>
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