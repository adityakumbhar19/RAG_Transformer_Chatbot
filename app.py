"""Run: streamlit run app.py"""
import queue
import threading
import time
import uuid
from pathlib import Path

import streamlit as st

import config
from ingest import ingest_pdf
from rag import retrieve, stream_answer
from store import list_sources, delete_source

st.set_page_config(page_title="Cognis", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# ChatGPT-style dark theme
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.stApp { background: #343541; }
section[data-testid="stSidebar"] { background: #202123; border-right: 1px solid #4D4D4F; }
section[data-testid="stSidebar"] * { color: #ECECF1 !important; }

/* Default sidebar buttons: plain, neutral, ChatGPT-style — no color fill */
section[data-testid="stSidebar"] .stButton>button {
    background: transparent !important;
    color: #ECECF1 !important;
    border: 1px solid #4D4D4F !important;
    border-radius: 8px;
    font-weight: 500;
    text-align: left !important;
    justify-content: flex-start !important;
}
section[data-testid="stSidebar"] .stButton>button:hover { background: #2A2B32 !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #2A2B32; border: 1px dashed #565869;
}
section[data-testid="stSidebar"] hr { border-color: #4D4D4F; }

.hero {
    background: #444654; padding: 24px 28px; border-radius: 12px;
    margin-bottom: 20px; border: 1px solid #565869;
}
.hero h1 { color: #ECECF1; margin: 0; font-size: 28px; }
.hero p  { color: #ACACBE; margin: 6px 0 0 0; font-size: 15px; }

.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp p, .stApp label, .stApp span, .stApp div { color: #ECECF1; }

/* Main-area buttons (suggested questions): plain neutral, subtle hover */
.stApp .stButton>button {
    border-radius: 8px; border: 1px solid #565869 !important;
    background: #40414F !important; color: #ECECF1 !important; font-weight: 500;
}
.stApp .stButton>button:hover {
    background: #4D4E5A !important; border-color: #6B6C7B !important;
}

div[data-testid="stChatMessage"] {
    background: #343541 !important; border: none !important;
    border-bottom: 1px solid #4D4D4F; border-radius: 0 !important;
    padding: 14px 10px; margin-bottom: 0;
}
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) {
    background: #444654 !important;
}
div[data-testid="stChatMessage"] p, div[data-testid="stChatMessage"] span,
div[data-testid="stChatMessage"] div, div[data-testid="stChatMessage"] li { color: #ECECF1 !important; }

div[data-testid="stExpander"] { background: #2A2B32; border: 1px solid #565869; border-radius: 8px; }
div[data-testid="stExpander"] p, div[data-testid="stExpander"] span,
div[data-testid="stExpander"] div { color: #D1D5DB !important; }
div[data-testid="stExpander"] summary { color: #ECECF1 !important; }

div[data-testid="stChatInput"] {
    background: #40414F !important; border: 1px solid #565869 !important; border-radius: 12px !important;
}
div[data-testid="stChatInput"] textarea { color: #ECECF1 !important; }
div[data-testid="stChatInput"] textarea::placeholder { color: #8E8EA0 !important; }

.badge {
    display: inline-block; background: #2A2B32; color: #ECECF1 !important;
    border: 1px solid #565869; padding: 3px 10px; border-radius: 999px;
    font-size: 12px; font-weight: 600; margin-right: 6px; margin-bottom: 4px;
}
.doc-row {
    display: flex; justify-content: space-between; align-items: center;
    background: #2A2B32; border: 1px solid #565869; border-radius: 8px;
    padding: 8px 12px; margin-bottom: 6px; font-size: 13px;
}
.brand {
    font-size: 22px;
    font-weight: 700;
    color: #ECECF1;
    letter-spacing: 0.3px;
    padding: 2px 0 6px 0;
}

/* "+ New chat" button: plain outlined, no fill — matches ChatGPT */
.newchat-btn button {
    background: transparent !important;
    border: 1px solid #565869 !important;
}
.newchat-btn button:hover { background: #2A2B32 !important; }

/* Recent chat list items: no border, no fill by default — just text.
   Only the active chat gets a subtle grey background, same as ChatGPT. */
section[data-testid="stSidebar"] .chat-item button,
section[data-testid="stSidebar"] .chat-item-active button {
    background: transparent !important;
    border: none !important;
    text-align: left !important;
    justify-content: flex-start !important;
    font-weight: 400 !important;
    color: #C5C5D2 !important;
    padding: 6px 8px !important;
    box-shadow: none !important;
}
section[data-testid="stSidebar"] .chat-item button:hover {
    background: #2A2B32 !important;
    color: #ECECF1 !important;
}
section[data-testid="stSidebar"] .chat-item-active button {
    background: #343541 !important;
    color: #ECECF1 !important;
    font-weight: 400 !important;
}
</style>
""", unsafe_allow_html=True)

SUGGESTED_QUESTIONS = [
    "What are neural networks?",
    "What is the difference between precision and recall?",
    "What is Retrieval-Augmented Generation (RAG)?",
    "What are common ways to reduce overfitting?",
    "What are Transformers and how do they differ from RNNs?",
    "What are the three training stages of an LLM?",
]

# ---------------------------------------------------------------------------
# Session state — multiple chats, ChatGPT-style
# ---------------------------------------------------------------------------
def _new_chat_id() -> str:
    return str(uuid.uuid4())


if "chats" not in st.session_state:
    # {chat_id: {"title": str, "history": [(role, text, hits), ...]}}
    first_id = _new_chat_id()
    st.session_state.chats = {first_id: {"title": "New chat", "history": []}}
    st.session_state.current_chat_id = first_id
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


def current_chat() -> dict:
    return st.session_state.chats[st.session_state.current_chat_id]


def start_new_chat():
    # If you're already sitting on an empty, unused chat, just stay on it
    # instead of piling up multiple blank chats behind the scenes.
    if not current_chat()["history"]:
        return
    new_id = _new_chat_id()
    st.session_state.chats[new_id] = {"title": "New chat", "history": []}
    st.session_state.current_chat_id = new_id


def switch_chat(chat_id: str):
    st.session_state.current_chat_id = chat_id
if "ingest_queue" not in st.session_state:
    st.session_state.ingest_queue = None       # queue.Queue, set when a job starts
if "ingest_thread" not in st.session_state:
    st.session_state.ingest_thread = None
if "ingest_log" not in st.session_state:
    st.session_state.ingest_log = []           # list of finished "file: N chunks" lines
if "ingest_status" not in st.session_state:
    st.session_state.ingest_status = None      # current (filename, stage, current, total)


# ---------------------------------------------------------------------------
# Background ingestion worker
# ---------------------------------------------------------------------------
def _run_ingest_job(file_paths: list[Path], q: "queue.Queue"):
    """Runs on a background thread so the UI stays responsive while large or
    multiple PDFs are being parsed and embedded. Progress is sent back to the
    main thread through a queue instead of touching Streamlit directly
    (Streamlit's UI calls are not thread-safe)."""
    for path in file_paths:
        def cb(stage, current, total, _name=path.name):
            q.put(("progress", _name, stage, current, total))
        try:
            n = ingest_pdf(path, progress_cb=cb)
            q.put(("file_done", path.name, n, None, None))
        except Exception as e:
            q.put(("file_error", path.name, str(e), None, None))
    q.put(("job_done", None, None, None, None))


def start_ingest_job(files):
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for f in files:
        path = config.PDF_DIR / f.name
        path.write_bytes(f.getbuffer())
        saved_paths.append(path)

    q = queue.Queue()
    thread = threading.Thread(target=_run_ingest_job, args=(saved_paths, q), daemon=True)
    st.session_state.ingest_queue = q
    st.session_state.ingest_thread = thread
    st.session_state.ingest_status = None
    thread.start()


def drain_ingest_queue():
    """Pulls any new progress messages into session_state so they can be drawn."""
    q = st.session_state.ingest_queue
    if q is None:
        return
    while not q.empty():
        kind, name, a, b, c = q.get()
        if kind == "progress":
            stage, current, total = a, b, c
            st.session_state.ingest_status = (name, stage, current, total)
        elif kind == "file_done":
            st.session_state.ingest_log.append(f"✅ {name}: {a} chunks")
            st.session_state.ingest_status = None
        elif kind == "file_error":
            st.session_state.ingest_log.append(f"❌ {name}: {a}")
            st.session_state.ingest_status = None
        elif kind == "job_done":
            st.session_state.ingest_thread = None
            st.session_state.ingest_queue = None
            st.session_state.ingest_status = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">🧠 Cognis</div>', unsafe_allow_html=True)
    st.divider()

    st.markdown('<div class="newchat-btn">', unsafe_allow_html=True)
    if st.button("➕  New chat", use_container_width=True):
        start_new_chat()
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    # --- Previous chats list (ChatGPT-style), newest first.
    # Only chats that actually have a message show up here — an empty,
    # just-started chat stays off the list until you send its first
    # message, same as ChatGPT. This avoids a duplicate "New chat" entry
    # sitting under the New Chat button itself.
    chat_ids = list(st.session_state.chats.keys())[::-1]
    for cid in chat_ids:
        chat = st.session_state.chats[cid]
        if not chat["history"]:
            continue
        is_active = cid == st.session_state.current_chat_id
        css_class = "chat-item-active" if is_active else "chat-item"
        st.markdown(f'<div class="{css_class}">', unsafe_allow_html=True)
        if st.button(chat["title"], key=f"chat_{cid}", use_container_width=True):
            switch_chat(cid)
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.divider()
    st.markdown("### 📤 Add PDFs")
    files = st.file_uploader(
        "Upload", type="pdf", accept_multiple_files=True, label_visibility="collapsed"
    )
    ingest_running = st.session_state.ingest_thread is not None
    if files and st.button("⬆️  Ingest", use_container_width=True, disabled=ingest_running):
        start_ingest_job(files)
        st.rerun()

    # --- Live progress for background ingestion ---
    drain_ingest_queue()
    if st.session_state.ingest_thread is not None:
        status = st.session_state.ingest_status
        if status:
            name, stage, current, total = status
            label = {"pages": "Parsing", "embed": "Embedding"}.get(stage, stage)
            st.caption(f"{label} **{name}** — {current}/{max(total, 1)}")
            st.progress(current / max(total, 1))
        else:
            st.caption("Starting ingestion...")
        time.sleep(0.4)
        st.rerun()

    for line in st.session_state.ingest_log[-5:]:
        st.caption(line)

    st.divider()
    st.markdown("### 📚 Indexed documents")
    sources = list_sources()
    if not sources:
        st.caption("No PDFs indexed yet.")
    else:
        for name, count in sources.items():
            c1, c2 = st.columns([4, 1])
            c1.caption(f"{name} — {count} chunks")
            if c2.button("🗑️", key=f"del_{name}", help=f"Remove {name}"):
                delete_source(name)
                st.rerun()

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>💬 Ask Your PDFs Anything</h1>
    <p>Upload one or more documents, click Ingest, then ask a question or tap a suggestion below.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Suggested question buttons
# ---------------------------------------------------------------------------
st.markdown("##### ✨ Try one of these")
cols = st.columns(3)
for i, qs in enumerate(SUGGESTED_QUESTIONS):
    with cols[i % 3]:
        if st.button(qs, key=f"suggest_{i}", use_container_width=True):
            st.session_state.pending_question = qs

st.divider()

# ---------------------------------------------------------------------------
# Chat history (for the currently selected chat only)
# ---------------------------------------------------------------------------
chat = current_chat()
for role, text, hits in chat["history"]:
    avatar = "🧑" if role == "user" else "🤖"
    with st.chat_message(role, avatar=avatar):
        st.markdown(text)

# ---------------------------------------------------------------------------
# Input (typed or from a suggestion button)
# ---------------------------------------------------------------------------
typed_q = st.chat_input("Ask a question about your PDFs")
q = st.session_state.pending_question or typed_q
st.session_state.pending_question = None

if q:
    # First message in a chat becomes its title, like ChatGPT
    if not chat["history"]:
        chat["title"] = (q[:40] + "…") if len(q) > 40 else q

    with st.chat_message("user", avatar="🧑"):
        st.markdown(q)
    chat["history"].append(("user", q, None))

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
    chat["history"].append(("assistant", reply, hits))