"""Run: streamlit run app.py --server.port 8502"""
import queue
from datetime import datetime
from html import escape
import threading
import time
import uuid
from pathlib import Path

import streamlit as st

import auth
import chat_db
import config
import redis_cache
from ingest import ingest_pdf
from ingest import ensure_metadata_current
from rag import (
    NO_RELEVANT_DOCUMENTS,
    is_relevant,
    retrieve,
    retrieve_vector_only,
    stream_answer,
    stream_continuation,
    needs_continuation,
)
from query_filters import extract_filters
from store import list_sources, delete_source

st.set_page_config(page_title="Rag Based Chatbot", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# ChatGPT-style dark theme
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.stApp { background: #212121; }
section[data-testid="stSidebar"] { background: #171717; border-right: 1px solid #2F2F2F; }
section[data-testid="stSidebar"] * { color: #ECECF1 !important; }

[data-testid="stAppViewContainer"] { background: #212121; }
[data-testid="stHeader"] { background: #212121 !important; }
[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    padding: 0 24px 120px !important;
}
[data-testid="stToolbar"] { display: none; }

/* ChatGPT-style sidebar toggle: compact, quiet, and easy to reach. */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"] button {
    width: 38px !important;
    height: 38px !important;
    min-width: 38px !important;
    padding: 0 !important;
    margin: 8px !important;
    border: 1px solid #4D4D4F !important;
    border-radius: 10px !important;
    background: #171717 !important;
    color: #ACACBE !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.18) !important;
    transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
}
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stSidebarCollapsedControl"] button:hover {
    background: #2F2F2F !important;
    border-color: #6B6C7B !important;
    color: #ECECF1 !important;
}
[data-testid="stSidebarCollapsedControl"] {
    background: #171717 !important;
    border-bottom: 1px solid #2F2F2F !important;
}

/* Default sidebar buttons: plain, neutral, ChatGPT-style — no color fill */
section[data-testid="stSidebar"] .stButton>button {
    background: transparent !important;
    color: #ECECF1 !important;
    border: 1px solid transparent !important;
    border-radius: 8px;
    font-weight: 500;
    text-align: left !important;
    justify-content: flex-start !important;
}
section[data-testid="stSidebar"] .stButton>button:hover { background: #2F2F2F !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #212121; border: 1px dashed #565869; border-radius: 8px;
}
section[data-testid="stSidebar"] hr { border-color: #2F2F2F; margin: 18px 0; }

.hero {
    background: transparent; padding: 8px 0 14px; border-radius: 0;
    margin: 0 auto 8px; width: min(100%, 920px); border: none;
}
.hero h1 { color: #ECECF1; margin: 0; font-size: 20px; }
.hero p  { color: #ACACBE; margin: 6px 0 0 0; font-size: 15px; }
.active-chat-bar {
    display: flex;
    align-items: center;
    min-height: 52px;
    padding: 0 8px;
    color: #D1D5DB;
    font-size: 15px;
    font-weight: 600;
    border-bottom: 1px solid #2F2F2F;
    margin: 0 auto 18px;
    width: min(100%, 960px);
}
.chat-date {
    width: min(100%, 920px);
    margin: 18px auto 10px;
    color: #8E8EA0 !important;
    font-size: 12px;
    text-align: center;
}
.active-chat-bar::after {
    content: "⌄";
    color: #8E8EA0;
    font-size: 16px;
    margin-left: 8px;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp p, .stApp label, .stApp span, .stApp div { color: #ECECF1; }

/* Main-area buttons (suggested questions): plain neutral, subtle hover */
.stApp .stButton>button {
    border-radius: 8px; border: 1px solid #565869 !important;
    background: #2F2F2F !important; color: #ECECF1 !important; font-weight: 500;
}
.stApp .stButton>button:hover {
    background: #3A3A3A !important; border-color: #6B6C7B !important;
}

div[data-testid="stChatMessage"] {
    background: transparent !important; border: none !important;
    border-radius: 0 !important;
    padding: 14px 0; margin: 0 auto; width: min(100%, 960px);
}
div[data-testid="stChatMessage"] [data-testid="stChatMessageAvatar"] {
    display: flex !important;
}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    width: min(100%, 960px) !important;
    margin: 0 auto !important;
    padding: 14px 0 !important;
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
}
div[data-testid="stChatMessage"] p, div[data-testid="stChatMessage"] span,
div[data-testid="stChatMessage"] div, div[data-testid="stChatMessage"] li { color: #ECECF1 !important; }

div[data-testid="stExpander"] { background: #2F2F2F; border: 1px solid #565869; border-radius: 8px; }
div[data-testid="stExpander"] p, div[data-testid="stExpander"] span,
div[data-testid="stExpander"] div { color: #D1D5DB !important; }
div[data-testid="stExpander"] summary { color: #ECECF1 !important; }

div[data-testid="stChatInput"] {
    max-width: 768px !important;
    margin: 0 auto 16px !important;
    background: #2F2F2F !important; border: 1px solid #565869 !important; border-radius: 26px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.18) !important;
}
div[data-testid="stChatInput"] textarea { color: #ECECF1 !important; padding: 10px 16px !important; }
div[data-testid="stChatInput"] textarea::placeholder { color: #8E8EA0 !important; }

.badge {
    display: inline-block; background: #2F2F2F; color: #ECECF1 !important;
    border: 1px solid #565869; padding: 3px 10px; border-radius: 999px;
    font-size: 12px; font-weight: 600; margin-right: 6px; margin-bottom: 4px;
}
.doc-row {
    display: flex; justify-content: space-between; align-items: center;
    background: #2A2B32; border: 1px solid #565869; border-radius: 8px;
    padding: 8px 12px; margin-bottom: 6px; font-size: 13px;
}
.brand {
    font-size: 17px;
    font-weight: 700;
    color: #ECECF1;
    letter-spacing: 0.3px;
    padding: 4px 8px 10px 8px;
}

section[data-testid="stSidebar"] [data-testid="stCheckbox"] {
    padding: 3px 8px;
    border-radius: 8px;
}
section[data-testid="stSidebar"] [data-testid="stCheckbox"]:hover { background: #2F2F2F; }
section[data-testid="stSidebar"] [data-testid="stCheckbox"] input { accent-color: #10A37F; }
section[data-testid="stSidebar"] [data-testid="stMultiSelect"] > div > div {
    background: #212121 !important;
    border-color: #565869 !important;
}

/* ---- Sidebar "New chat" + Recents list, ChatGPT-style ----
   Streamlit puts a widget's key on its container as the class "st-key-<key>",
   so these rules target the real buttons (HTML wrapper divs can't wrap widgets). */
section[data-testid="stSidebar"] .st-key-new_chat .stButton>button,
section[data-testid="stSidebar"] .st-key-recents .stButton>button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 8px !important;
    color: #ECECF1 !important;
    font-weight: 400 !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 6px 10px !important;
    min-height: 0 !important;
}
section[data-testid="stSidebar"] .st-key-new_chat .stButton>button {
    background: #2F2F2F !important;
    border: 1px solid #4D4D4F !important;
    font-weight: 600 !important;
    padding: 8px 12px !important;
}
section[data-testid="stSidebar"] .st-key-new_chat .stButton>button:hover,
section[data-testid="stSidebar"] .st-key-recents .stButton>button:hover {
    background: #2F2F2F !important;
}
section[data-testid="stSidebar"] [class*="st-key-pinned_section_toggle"] .stButton>button,
section[data-testid="stSidebar"] [class*="st-key-chats_section_toggle"] .stButton>button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #ACACBE !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    line-height: 1.35 !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 12px 10px 8px !important;
}
section[data-testid="stSidebar"] [class*="st-key-pinned_section_toggle"] .stButton>button:hover,
section[data-testid="stSidebar"] [class*="st-key-chats_section_toggle"] .stButton>button:hover {
    background: #2F2F2F !important;
    color: #ECECF1 !important;
}
section[data-testid="stSidebar"] .st-key-sidebar_view_all .stButton>button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #8E8EA0 !important;
    font-size: 12px !important;
    justify-content: flex-start !important;
    padding: 5px 10px !important;
}
section[data-testid="stSidebar"] .st-key-sidebar_view_all .stButton>button:hover {
    background: #2A2B32 !important;
    color: #ECECF1 !important;
}
/* Chat actions stay hidden behind a compact three-dot popover trigger. */
section[data-testid="stSidebar"] [class*="st-key-chat_menu_"] button {
    min-width: 32px !important;
    width: 32px !important;
    height: 32px !important;
    padding: 0 !important;
    border: none !important;
    background: transparent !important;
    color: #ACACBE !important;
    font-size: 18px !important;
    line-height: 1 !important;
    box-shadow: none !important;
}
section[data-testid="stSidebar"] [class*="st-key-chat_menu_"] button:hover {
    background: #2A2B32 !important;
    color: #ECECF1 !important;
}
/* Recents: tight spacing, one line per chat, long titles end with "..." */
section[data-testid="stSidebar"] .st-key-recents,
section[data-testid="stSidebar"] .st-key-recents [data-testid="stVerticalBlock"],
section[data-testid="stSidebar"] .st-key-pinned_chats,
section[data-testid="stSidebar"] .st-key-pinned_chats [data-testid="stVerticalBlock"] {
    gap: 2px !important;
}
section[data-testid="stSidebar"] .st-key-recents [data-testid="stHorizontalBlock"],
section[data-testid="stSidebar"] .st-key-pinned_chats [data-testid="stHorizontalBlock"] {
    align-items: center !important;
    gap: 4px !important;
    min-height: 32px !important;
}
section[data-testid="stSidebar"] .st-key-recents [data-testid="stHorizontalBlock"] > div,
section[data-testid="stSidebar"] .st-key-pinned_chats [data-testid="stHorizontalBlock"] > div {
    align-self: center !important;
}
section[data-testid="stSidebar"] .st-key-recents .stButton>button > div,
section[data-testid="stSidebar"] .st-key-recents .stButton>button p {
    width: 100%;
    min-width: 0;
    margin: 0 !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    white-space: nowrap !important;
    text-align: left !important;
}
section[data-testid="stSidebar"] .st-key-pinned_chats .stButton>button > div,
section[data-testid="stSidebar"] .st-key-pinned_chats .stButton>button p {
    width: 100%;
    min-width: 0;
    margin: 0 !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    white-space: nowrap !important;
    text-align: left !important;
}
/* The chat you're currently in: soft highlight only */
section[data-testid="stSidebar"] [class*="st-key-chat_active_"] .stButton>button {
    background: transparent !important;
    border-color: transparent !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has([class*="st-key-chat_active_"]) {
    background: #2F2F2F !important;
    border: 1px solid #4D4D4F !important;
    border-radius: 8px !important;
    padding: 1px 3px !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has([class*="st-key-chat_active_"]) .stButton>button:hover {
    background: #3A3A3A !important;
}
.recents-label {
    color: #ACACBE !important; font-size: 13px; font-weight: 700;
    padding: 14px 10px 6px 10px;
    letter-spacing: 0.1px;
}
section[data-testid="stSidebar"] .recents-label { color: #8E8EA0 !important; }
section[data-testid="stSidebar"] .sidebar-section-label {
    color: #ACACBE !important;
    font-size: 13px;
    font-weight: 700;
    padding: 14px 10px 6px 10px;
}

/* Small muted line under an answer: "cached" or "generated in Xs" */
div[data-testid="stChatMessage"] .resp-note {
    color: #8E8EA0 !important; font-size: 12px; margin-top: 6px;
}
.auth-shell { max-width: 460px; margin: 12vh auto 0; text-align: center; }
.auth-card { margin-bottom: 28px; }
.auth-mark { font-size: 34px; margin-bottom: 8px; }
.auth-card h1 { font-size: 30px; margin: 0 0 8px; }
.auth-card p { color: #ACACBE !important; margin: 0; }
.auth-shell [data-testid="stTabs"] { background: #2F2F2F; border: 1px solid #565869; border-radius: 12px; padding: 18px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Local account gate
# ---------------------------------------------------------------------------
def render_auth_page():
    st.markdown(
        """<div class="auth-shell">
            <div class="auth-card">
                <div class="auth-mark">🧠</div>
                <h1>Welcome to Rag Based Chatbot</h1>
                <p>Sign in to continue to your private document workspace.</p>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )
    login_tab, signup_tab = st.tabs(["Log in", "Create account"])
    with login_tab:
        with st.form("login_form"):
            email = st.text_input("Email", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Continue", use_container_width=True)
        if submitted:
            user = auth.authenticate(email, password)
            if user is None:
                st.error("Incorrect email or password.")
            else:
                st.session_state.auth_user = user
                st.rerun()
    with signup_tab:
        with st.form("signup_form"):
            email = st.text_input("Email", key="signup_email")
            password = st.text_input("Password", type="password", key="signup_password")
            confirm = st.text_input("Confirm password", type="password", key="signup_confirm")
            submitted = st.form_submit_button("Create account", use_container_width=True)
        if submitted:
            if password != confirm:
                st.error("Passwords do not match.")
            else:
                created, message = auth.register(email, password)
                if created:
                    st.success(message)
                else:
                    st.error(message)


if "auth_user" not in st.session_state:
    st.session_state.auth_user = None
if st.session_state.auth_user is None:
    render_auth_page()
    st.stop()

current_user = st.session_state.auth_user
ensure_metadata_current()

# ---------------------------------------------------------------------------
# Session state — multiple chats, ChatGPT-style
# ---------------------------------------------------------------------------
def _new_chat_id() -> str:
    return str(uuid.uuid4())


if "chats" not in st.session_state:
    # {chat_id: {"title": str, "history": [(role, text, note), ...]}}
    # Saved chats come back from Postgres (an empty list if the database is off).
    st.session_state.chats = {
        c["id"]: {
            "title": c["title"],
            "pinned": c.get("pinned", False),
            "history": c["history"],
        }
        for c in chat_db.load_chats(current_user["id"])
    }
    # Always open on a fresh blank chat; the saved ones sit in Recents.
    first_id = _new_chat_id()
    st.session_state.chats[first_id] = {"title": "New chat", "pinned": False, "history": []}
    st.session_state.current_chat_id = first_id
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "sidebar_sections" not in st.session_state:
    st.session_state.sidebar_sections = {"pinned": True, "chats": True, "show_all": False}


def current_chat() -> dict:
    return st.session_state.chats[st.session_state.current_chat_id]


def start_new_chat():
    # If you're already sitting on an empty, unused chat, just stay on it
    # instead of piling up multiple blank chats behind the scenes.
    if not current_chat()["history"]:
        return
    new_id = _new_chat_id()
    st.session_state.chats[new_id] = {"title": "New chat", "pinned": False, "history": []}
    st.session_state.current_chat_id = new_id


def switch_chat(chat_id: str):
    st.session_state.current_chat_id = chat_id


def delete_chat(chat_id: str):
    """Delete a chat from persistence and keep the UI on a valid chat."""
    chat_db.delete_chat(current_user["id"], chat_id)
    st.session_state.chats.pop(chat_id, None)
    if chat_id == st.session_state.current_chat_id:
        new_id = _new_chat_id()
        st.session_state.chats[new_id] = {"title": "New chat", "pinned": False, "history": []}
        st.session_state.current_chat_id = new_id


def toggle_pin(chat_id: str):
    chat = st.session_state.chats[chat_id]
    chat["pinned"] = not chat.get("pinned", False)
    chat_db.set_pinned(current_user["id"], chat_id, chat["pinned"])


def render_chat_row(chat_id: str):
    chat_item = st.session_state.chats[chat_id]
    is_active = chat_id == st.session_state.current_chat_id
    title_col, menu_col = st.columns([6, 1], gap="small")
    button_key = f"chat_active_{chat_id}" if is_active else f"chat_{chat_id}"
    if title_col.button(
        chat_item["title"],
        key=button_key,
        use_container_width=True,
    ):
        switch_chat(chat_id)
        st.rerun()
    with menu_col.popover(
        "",
        key=f"chat_menu_{chat_id}",
        icon=":material/more_horiz:",
        help=f"More options for {chat_item['title']}",
    ):
        pin_label = "Unpin" if chat_item.get("pinned", False) else "Pin"
        pin_icon = ":material/push_pin:"
        if st.button(pin_label, key=f"pin_chat_{chat_id}", icon=pin_icon, use_container_width=True):
            toggle_pin(chat_id)
            st.rerun()
        if st.button(
            "Delete",
            key=f"delete_chat_{chat_id}",
            icon=":material/delete:",
            use_container_width=True,
        ):
            delete_chat(chat_id)
            st.rerun()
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
    st.markdown('<div class="brand">🧠 Rag Based Chatbot</div>', unsafe_allow_html=True)
    st.caption(current_user["email"])
    if st.button("Log out", key="logout", icon=":material/logout:", use_container_width=True):
        st.session_state.clear()
        st.rerun()

    if st.button("New chat", key="new_chat", icon=":material/edit_square:", use_container_width=True):
        start_new_chat()
        st.rerun()

    # Pinned and recent chats are newest first. Empty chats stay hidden.
    visible_ids = [
        cid for cid in reversed(list(st.session_state.chats))
        if st.session_state.chats[cid]["history"]
    ]
    pinned_ids = [cid for cid in visible_ids if st.session_state.chats[cid].get("pinned", False)]
    recent_ids = [cid for cid in visible_ids if cid not in pinned_ids]
    if pinned_ids:
        pinned_label = "📌  Pinned  ▾" if st.session_state.sidebar_sections["pinned"] else "📌  Pinned  ▸"
        with st.container(key="pinned_section_toggle"):
            if st.button(pinned_label, key="toggle_pinned", use_container_width=True):
                st.session_state.sidebar_sections["pinned"] = not st.session_state.sidebar_sections["pinned"]
                st.rerun()
        if st.session_state.sidebar_sections["pinned"]:
            with st.container(key="pinned_chats"):
                for cid in pinned_ids:
                    render_chat_row(cid)
    if recent_ids:
        chats_label = "💬  Chats and tasks  ▾" if st.session_state.sidebar_sections["chats"] else "💬  Chats and tasks  ▸"
        with st.container(key="chats_section_toggle"):
            if st.button(chats_label, key="toggle_chats", use_container_width=True):
                st.session_state.sidebar_sections["chats"] = not st.session_state.sidebar_sections["chats"]
                st.rerun()
        if st.session_state.sidebar_sections["chats"]:
            shown_recent_ids = (
                recent_ids if st.session_state.sidebar_sections["show_all"] else recent_ids[:5]
            )
            with st.container(key="recents"):
                for cid in shown_recent_ids:
                    render_chat_row(cid)
            if len(recent_ids) > 5:
                view_all_label = "View less" if st.session_state.sidebar_sections["show_all"] else "View all"
                with st.container(key="sidebar_view_all"):
                    if st.button(view_all_label, key="view_all_chats", use_container_width=True):
                        st.session_state.sidebar_sections["show_all"] = not st.session_state.sidebar_sections["show_all"]
                        st.rerun()

    st.divider()
    st.markdown("### 📤 Add PDFs")
    show_retrieval_comparison = st.checkbox(
        "Show old vs new retrieval in chat",
        value=False,
        help="Compare the original Chroma-only results with BM25 + RRF + CrossEncoder results.",
    )
    selected_methods = st.multiselect(
        "Retrieval methods",
        options=["BM25", "RRF", "CrossEncoder"],
        default=["BM25", "RRF", "CrossEncoder"],
        help="Choose which retrieval methods should be used for chat answers.",
    )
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

chat = current_chat()

# ---------------------------------------------------------------------------
# Active chat header
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="active-chat-bar">{}</div>'.format(escape(chat["title"])),
    unsafe_allow_html=True,
)

st.divider()

# ---------------------------------------------------------------------------
# Chat history (for the currently selected chat only)
# ---------------------------------------------------------------------------
if chat["history"]:
    date_label = datetime.now().strftime("%a, %b %d at %I:%M %p").replace(" 0", " ")
    st.markdown(f'<div class="chat-date">{date_label}</div>', unsafe_allow_html=True)

def render_note(note):
    if note and config.SHOW_RESPONSE_INFO:
        st.markdown(f'<div class="resp-note">{note}</div>', unsafe_allow_html=True)


def retrieval_comparison_markdown(old_hits, new_hits) -> str:
    """Build a compact before/after report to display with the chat answer."""
    lines = ["\n\n---\n\n### Retrieval comparison", "**Before: Chroma vector search**"]
    if not old_hits:
        lines.append("- No results")
    else:
        for rank, hit in enumerate(old_hits, start=1):
            preview = " ".join(hit["text"].split())[:140]
            lines.append(
                f"- {rank}. `{hit['source']}` p.{hit['page']} "
                f"(semantic score: {hit['semantic_score']:.3f}) - {preview}..."
            )

    lines.append("\n**Now: BM25 + RRF + CrossEncoder**")
    if not new_hits:
        lines.append("- No results")
    else:
        for rank, hit in enumerate(new_hits, start=1):
            preview = " ".join(hit["text"].split())[:140]
            rerank_score = hit.get("rerank_score")
            score = f"{rerank_score:.3f}" if rerank_score is not None else "n/a"
            sources = ", ".join(hit.get("retrieval_sources", [])) or "n/a"
            lines.append(
                f"- {rank}. `{hit['source']}` p.{hit['page']} "
                f"(rerank score: {score}; found by: {sources}) - {preview}..."
            )
    return "\n".join(lines)


for role, text, note in chat["history"]:
    avatar = "🧑" if role == "user" else "🤖"
    with st.chat_message(role, avatar=avatar):
        st.markdown(text)
        render_note(note)

# ---------------------------------------------------------------------------
# Input (typed or from a suggestion button)
# ---------------------------------------------------------------------------
typed_q = st.chat_input("Ask a question about your PDFs")
q = st.session_state.pending_question or typed_q
st.session_state.pending_question = None

if q:
    # First message in a chat becomes its title, like ChatGPT
    if not chat["history"]:
        chat["title"] = (q[:60] + "…") if len(q) > 60 else q

    with st.chat_message("user", avatar="🧑"):
        st.markdown(q)
    chat["history"].append(("user", q, None))

    started = time.perf_counter()
    query_filters = extract_filters(q)
    if query_filters:
        filter_summary = " · ".join(
            f"{name.replace('_', ' ').title()}: {value}"
            for name, value in query_filters.items()
        )
        st.caption(f"Detected filters: {filter_summary}")
    cache_key = redis_cache.make_key(q, selected_methods, query_filters)
    cache_started = time.perf_counter()
    cached = redis_cache.get_answer(cache_key)
    cache_elapsed = time.perf_counter() - cache_started

    with st.chat_message("assistant", avatar="🤖"):
        note = None
        persist = False   # only real answers go to Postgres, not errors or "no documents" notices
        hits = []

        if cached is not None and not show_retrieval_comparison:
            reply = cached
            st.markdown(reply)
            note = f"⚡ Served from Redis cache · {time.perf_counter() - started:.2f}s"
            persist = True
        else:
            retrieval_started = time.perf_counter()
            old_hits = (
                retrieve_vector_only(q, filters=query_filters)
                if show_retrieval_comparison else []
            )
            hits = retrieve(q, methods=selected_methods, filters=query_filters)
            retrieval_elapsed = time.perf_counter() - retrieval_started

            if cached is not None:
                reply = cached
                st.markdown(reply)
                note = (
                    f"⚡ Served from Redis cache · {time.perf_counter() - started:.2f}s "
                    f"(cache {cache_elapsed * 1000:.0f} ms; comparison retrieval "
                    f"{retrieval_elapsed:.2f}s)"
                )
                persist = True
            elif not hits:
                reply = (
                    "No documents match the detected filters."
                    if query_filters
                    else "No documents ingested yet. Upload a PDF and click Ingest."
                )
                st.markdown(reply)
            elif not is_relevant(hits):
                reply = NO_RELEVANT_DOCUMENTS
                st.markdown(reply)
            else:
                try:
                    generation_started = time.perf_counter()
                    reply = st.write_stream(stream_answer(q, hits))
                    if needs_continuation(reply):
                        reply += st.write_stream(stream_continuation(q, hits, reply))
                    generation_elapsed = time.perf_counter() - generation_started
                    redis_cache.store_answer(cache_key, reply)
                    note = (
                        f"Generated in {time.perf_counter() - started:.1f}s "
                        f"(retrieval {retrieval_elapsed:.2f}s; "
                        f"generation {generation_elapsed:.2f}s)"
                    )
                    persist = True
                except Exception as e:
                    reply = f"Model error: {e}"
                    st.error(reply)
        render_note(note)
        display_reply = reply
        if show_retrieval_comparison:
            comparison = retrieval_comparison_markdown(old_hits, hits)
            st.markdown(comparison)
            display_reply += comparison
    chat["history"].append(("assistant", display_reply, note))
    if persist:
        chat_db.save_exchange(
            current_user["id"],
            st.session_state.current_chat_id,
            chat["title"],
            q,
            display_reply,
            note,
        )

    # The sidebar is drawn before the question is handled, so refresh once the
    # answer is saved: the new chat then shows up in Recents immediately
    # (and the cache hit/miss counter is current). History re-renders as-is.
    st.rerun()