from uuid import uuid4

import psycopg
from psycopg import Connection


def get_user_by_email(
    connection: Connection,
    email: str,
) -> dict | None:
    """Find a user by email address."""

    row = connection.execute(
        """
        SELECT
            id::text,
            name,
            email,
            password_hash,
            is_active,
            created_at
        FROM users
        WHERE LOWER(TRIM(email)) = %s
        """,
        (email.strip().lower(),),
    ).fetchone()

    if row is None:
        return None

    return {
        "id": row[0],
        "name": row[1],
        "email": row[2],
        "password_hash": row[3],
        "is_active": row[4],
        "created_at": row[5],
    }


def get_user_by_id(
    connection: Connection,
    user_id: str,
) -> dict | None:
    """Find a user by their UUID."""

    row = connection.execute(
        """
        SELECT
            id::text,
            name,
            email,
            password_hash,
            is_active,
            created_at
        FROM users
        WHERE id = %s
        """,
        (user_id,),
    ).fetchone()

    if row is None:
        return None

    return {
        "id": row[0],
        "name": row[1],
        "email": row[2],
        "password_hash": row[3],
        "is_active": row[4],
        "created_at": row[5],
    }


def create_user(
    connection: Connection,
    name: str,
    email: str,
    password_hash: str,
) -> dict:
    """Insert a new user and return the created user record."""

    user_id = str(uuid4())
    normalized_email = email.strip().lower()

    row = connection.execute(
        """
        INSERT INTO users (
            id,
            name,
            email,
            password_hash
        )
        VALUES (%s, %s, %s, %s)
        RETURNING
            id::text,
            name,
            email,
            password_hash,
            is_active,
            created_at
        """,
        (
            user_id,
            name.strip(),
            normalized_email,
            password_hash,
        ),
    ).fetchone()

    return {
        "id": row[0],
        "name": row[1],
        "email": row[2],
        "password_hash": row[3],
        "is_active": row[4],
        "created_at": row[5],
    }