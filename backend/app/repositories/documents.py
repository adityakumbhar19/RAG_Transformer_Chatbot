from uuid import UUID

from psycopg import Connection


def create_document(
    connection: Connection,
    document_id: UUID,
    user_id: UUID,
    original_filename: str,
    storage_key: str,
    file_size_bytes: int,
    sha256: str,
) -> dict:
    row = connection.execute(
        """
        INSERT INTO documents (
            id,
            user_id,
            original_filename,
            storage_key,
            content_type,
            file_size_bytes,
            sha256
        )
        VALUES (%s, %s, %s, %s, 'application/pdf', %s, %s)
        RETURNING
            id,
            original_filename,
            content_type,
            file_size_bytes,
            sha256,
            status,
            created_at
        """,
        (
            document_id,
            user_id,
            original_filename,
            storage_key,
            file_size_bytes,
            sha256,
        ),
    ).fetchone()

    return _document_to_dict(row)


def get_document(
    connection: Connection,
    document_id: UUID,
    user_id: UUID,
) -> dict | None:
    row = connection.execute(
        """
        SELECT
            id,
            original_filename,
            content_type,
            file_size_bytes,
            sha256,
            status,
            created_at,
            storage_key
        FROM documents
        WHERE id = %s AND user_id = %s
        """,
        (document_id, user_id),
    ).fetchone()

    if row is None:
        return None

    return {
        **_document_to_dict(row[:7]),
        "storage_key": row[7],
    }


def list_documents(
    connection: Connection,
    user_id: UUID,
) -> list[dict]:
    rows = connection.execute(
        """
        SELECT
            id,
            original_filename,
            content_type,
            file_size_bytes,
            sha256,
            status,
            created_at
        FROM documents
        WHERE user_id = %s
        ORDER BY created_at DESC
        """,
        (user_id,),
    ).fetchall()

    return [_document_to_dict(row) for row in rows]


def delete_document(
    connection: Connection,
    document_id: UUID,
    user_id: UUID,
) -> str | None:
    row = connection.execute(
        """
        DELETE FROM documents
        WHERE id = %s AND user_id = %s
        RETURNING storage_key
        """,
        (document_id, user_id),
    ).fetchone()

    return row[0] if row else None


def _document_to_dict(row) -> dict:
    return {
        "id": row[0],
        "original_filename": row[1],
        "content_type": row[2],
        "file_size_bytes": row[3],
        "sha256": row[4],
        "status": row[5],
        "created_at": row[6],
    }

def update_document_status(
    connection: Connection,
    document_id: UUID,
    user_id: UUID,
    new_status: str,
) -> bool:
    """Update the status of a document owned by the specified user."""

    allowed_statuses = {
        "uploaded",
        "processing",
        "indexed",
        "failed",
    }

    if new_status not in allowed_statuses:
        raise ValueError(f"Invalid document status: {new_status}")

    row = connection.execute(
        """
        UPDATE documents
        SET status = %s,
            updated_at = CURRENT_TIMESTAMP
        WHERE id = %s AND user_id = %s
        RETURNING id
        """,
        (new_status, document_id, user_id),
    ).fetchone()

    return row is not None
