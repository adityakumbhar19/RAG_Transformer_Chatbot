"""Local email/password authentication for the Streamlit app."""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from pathlib import Path

_DB_PATH = Path(__file__).with_name("auth.db")
_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_ITERATIONS = 310_000


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(_DB_PATH)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS users (
               id TEXT PRIMARY KEY,
               email TEXT NOT NULL UNIQUE,
               password_hash TEXT NOT NULL,
               salt TEXT NOT NULL,
               created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
           )"""
    )
    connection.commit()
    return connection


def _normalize_email(email: str) -> str:
    return (email or "").strip().casefold()


def _hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _ITERATIONS
    ).hex()


def register(email: str, password: str) -> tuple[bool, str]:
    """Create an account and return (success, user-facing message)."""
    normalized_email = _normalize_email(email)
    if not _EMAIL_PATTERN.fullmatch(normalized_email):
        return False, "Enter a valid email address."
    if len(password or "") < 8:
        return False, "Password must be at least 8 characters."

    salt = secrets.token_bytes(16)
    password_hash = _hash_password(password, salt)
    user_id = secrets.token_urlsafe(16)
    connection = _connect()
    try:
        connection.execute(
            "INSERT INTO users (id, email, password_hash, salt) VALUES (?, ?, ?, ?)",
            (user_id, normalized_email, password_hash, salt.hex()),
        )
        connection.commit()
    except sqlite3.IntegrityError:
        return False, "An account with that email already exists."
    finally:
        connection.close()
    return True, "Account created. You can now sign in."


def authenticate(email: str, password: str) -> dict | None:
    """Return the user record for valid credentials, otherwise None."""
    normalized_email = _normalize_email(email)
    connection = _connect()
    try:
        row = connection.execute(
            "SELECT id, email, password_hash, salt FROM users WHERE email = ?",
            (normalized_email,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        return None

    user_id, stored_email, stored_hash, salt_hex = row
    candidate_hash = _hash_password(password or "", bytes.fromhex(salt_hex))
    if not hmac.compare_digest(candidate_hash, stored_hash):
        return None
    return {"id": user_id, "email": stored_email}
