"""Postgres storage for Cognis chats.

Two tables:
    chats     one row per conversation (id, title, timestamps)
    messages  one row per question / answer, linked to its chat

The app keeps working copies of chats in Streamlit's session state, so normal
page refreshes never touch the database. Postgres is only used to:
    * load saved chats when a browser session starts,
    * save each finished question + answer,
    * delete a chat.

Like the Redis cache, this module never crashes the app: if Postgres is down,
misconfigured, or `psycopg` isn't installed, every function quietly does nothing
(chats then live in memory only, exactly as before).
"""
import time

import config

try:
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
except ImportError:  # driver not installed -> chats stay in memory
    psycopg = None

_RETRY_SECONDS = 15   # after a failed connection, wait this long before trying again
_state = {"ok": None, "retry_at": 0.0, "schema_ready": False}

_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS chats (
           id         TEXT PRIMARY KEY,
           title      TEXT NOT NULL DEFAULT 'New chat',
            user_id    TEXT,
           created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
           updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
       )""",
        "ALTER TABLE chats ADD COLUMN IF NOT EXISTS user_id TEXT",
    "ALTER TABLE chats ADD COLUMN IF NOT EXISTS pinned BOOLEAN NOT NULL DEFAULT FALSE",
    """CREATE TABLE IF NOT EXISTS messages (
           id         BIGSERIAL PRIMARY KEY,
           chat_id    TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
           role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
           content    TEXT NOT NULL,
           note       TEXT,
           created_at TIMESTAMPTZ NOT NULL DEFAULT now()
       )""",
    "CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages (chat_id, id)",
    "CREATE INDEX IF NOT EXISTS idx_chats_created ON chats (created_at DESC)",
]


def _ensure_database() -> None:
    """Creates the target database if it doesn't exist yet (needs a reachable server
    and valid credentials; raises otherwise, which the caller treats as 'offline')."""
    target = conninfo_to_dict(config.DATABASE_URL).get("dbname") or "postgres"
    admin = make_conninfo(config.DATABASE_URL, dbname="postgres")
    with psycopg.connect(admin, autocommit=True, connect_timeout=2) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target,)).fetchone()
        if not exists:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target)))


def _connect():
    """Opens a connection (creating database + tables the first time). None if unavailable."""
    if not config.DB_ENABLED or psycopg is None:
        return None
    if time.time() < _state["retry_at"]:
        return None
    conn = None
    try:
        try:
            conn = psycopg.connect(config.DATABASE_URL, connect_timeout=2)
        except psycopg.OperationalError:
            _ensure_database()   # missing database? create it, then retry once
            conn = psycopg.connect(config.DATABASE_URL, connect_timeout=2)
        if not _state["schema_ready"]:
            for statement in _SCHEMA:
                conn.execute(statement)
            conn.commit()
            _state["schema_ready"] = True
        return conn
    except Exception:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        _state["ok"] = False
        _state["retry_at"] = time.time() + _RETRY_SECONDS
        return None


def _run(fn, default=None):
    """Runs fn(conn) in one transaction (commit on success, rollback on error)."""
    conn = _connect()
    if conn is None:
        return default
    try:
        with conn:   # commits, or rolls back on error, then closes the connection
            result = fn(conn)
        _state["ok"] = True
        return result
    except Exception:
        _state["ok"] = False
        _state["retry_at"] = time.time() + _RETRY_SECONDS
        return default


def status() -> str:
    """'on', 'off', 'disabled' or 'no_driver' — last known state, no new connection made."""
    if not config.DB_ENABLED:
        return "disabled"
    if psycopg is None:
        return "no_driver"
    return "on" if _state["ok"] else "off"


def load_chats(user_id: str, limit: int | None = None) -> list[dict]:
    """Returns saved chats oldest -> newest:
    [{"id": ..., "title": ..., "history": [(role, text, note), ...]}, ...]"""
    limit = limit or config.MAX_CHATS_LOADED

    def _do(conn):
        rows = conn.execute(
                """WITH recent AS (
                         SELECT id FROM chats
                         WHERE user_id = %s
                         ORDER BY created_at DESC LIMIT %s
                    )
               SELECT c.id, c.title, c.pinned, m.role, m.content, m.note
               FROM chats c
               JOIN recent r ON r.id = c.id
               LEFT JOIN messages m ON m.chat_id = c.id
               ORDER BY c.created_at ASC, m.id ASC""",
                (user_id, limit),
        ).fetchall()
        chats: dict[str, dict] = {}
        for chat_id, title, pinned, role, content, note in rows:
            chat = chats.setdefault(
                chat_id,
                {"id": chat_id, "title": title, "pinned": pinned, "history": []},
            )
            if role is not None:
                chat["history"].append((role, content, note))
        return list(chats.values())

    return _run(_do, [])


def save_exchange(
    user_id: str,
    chat_id: str,
    title: str,
    question: str,
    answer: str,
    note: str | None = None,
) -> bool:
    """Saves one question + answer (creating the chat row on its first exchange)."""
    def _do(conn):
        conn.execute(
                """INSERT INTO chats (id, user_id, title) VALUES (%s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET updated_at = now()
                    WHERE chats.user_id = EXCLUDED.user_id""",
                (chat_id, user_id, title),
        )
        conn.execute(
            "INSERT INTO messages (chat_id, role, content, note) VALUES (%s, 'user', %s, NULL)",
            (chat_id, question),
        )
        conn.execute(
            "INSERT INTO messages (chat_id, role, content, note) VALUES (%s, 'assistant', %s, %s)",
            (chat_id, answer, note),
        )
        return True

    return bool(_run(_do, False))


def delete_chat(user_id: str, chat_id: str) -> None:
    """Permanently removes a chat and all its messages."""
    _run(
        lambda conn: conn.execute(
            "DELETE FROM chats WHERE id = %s AND user_id = %s", (chat_id, user_id)
        )
    )


def set_pinned(user_id: str, chat_id: str, pinned: bool) -> None:
    """Persist whether a chat belongs in the pinned section."""
    _run(
        lambda conn: conn.execute(
            "UPDATE chats SET pinned = %s WHERE id = %s AND user_id = %s",
            (pinned, chat_id, user_id),
        )
    )
