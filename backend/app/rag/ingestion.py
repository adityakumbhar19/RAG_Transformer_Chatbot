
import logging
import sys
from pathlib import Path
from uuid import UUID

import psycopg
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.rag.embeddings import embed_texts
from app.rag.vector_store import (
    delete_document_chunks,
    upsert_chunks,
)
from app.services.document_storage import get_storage_root


logger = logging.getLogger(__name__)


# Make the existing root-level parse.py and config.py importable.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from parse import extract_pages


splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def update_document_status(
    document_id: UUID,
    user_id: UUID,
    new_status: str,
) -> None:
    """Update status only when the document belongs to this user."""

    with psycopg.connect(
        settings.database_url,
        connect_timeout=5,
    ) as connection:
        result = connection.execute(
            """
            UPDATE documents
            SET status = %s,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = %s
              AND user_id = %s
            """,
            (new_status, document_id, user_id),
        )

        if result.rowcount != 1:
            raise RuntimeError(
                "Document not found while updating ingestion status."
            )


def ingest_document(
    document_id: UUID,
    user_id: UUID,
) -> int:
    """Extract, chunk, embed, and index one user's PDF."""

    # Fetch the stored file path using both IDs.
    with psycopg.connect(
        settings.database_url,
        connect_timeout=5,
    ) as connection:
        row = connection.execute(
            """
            SELECT storage_key, original_filename
            FROM documents
            WHERE id = %s AND user_id = %s
            """,
            (document_id, user_id),
        ).fetchone()

    if row is None:
        raise FileNotFoundError("Document not found.")

    storage_key, original_filename = row

    storage_root = get_storage_root()
    pdf_path = (storage_root / storage_key).resolve()

    if not pdf_path.is_relative_to(storage_root):
        raise RuntimeError("Invalid document storage path.")

    if not pdf_path.is_file():
        raise FileNotFoundError("Stored PDF file does not exist.")

    # 1. Extract text page by page using the existing parser.
    pages = extract_pages(pdf_path)

    # 2. Split text while preserving the page number of each chunk.
    chunks: list[str] = []
    chunk_pages: list[int] = []

    for page in pages:
        page_chunks = splitter.split_text(page["text"])

        for chunk in page_chunks:
            if chunk.strip():
                chunks.append(chunk)
                chunk_pages.append(page["page"])

    if not chunks:
        raise ValueError(
            "No extractable text found in this PDF. "
            "It may require OCR."
        )

    # 3. Generate OpenAI embeddings.
    embeddings = embed_texts(chunks)

    # 4. Replace any previous vectors for this document.
    delete_document_chunks(document_id)

    # 5. Store chunks with user and document ownership metadata.
    stored_count = upsert_chunks(
        user_id=user_id,
        document_id=document_id,
        source=original_filename,
        chunks=chunks,
        pages=chunk_pages,
        embeddings=embeddings,
    )

    return stored_count


def ingest_document_task(
    document_id: UUID,
    user_id: UUID,
) -> None:
    """Background task wrapper that updates document status."""

    try:
        update_document_status(
            document_id,
            user_id,
            "processing",
        )

        chunk_count = ingest_document(
            document_id,
            user_id,
        )

        if chunk_count <= 0:
            raise ValueError("No chunks were indexed.")

        update_document_status(
            document_id,
            user_id,
            "indexed",
        )

        logger.info(
            "Document %s indexed successfully with %s chunks.",
            document_id,
            chunk_count,
        )

    except Exception:
        logger.exception(
            "Document ingestion failed: %s",
            document_id,
        )

        try:
            update_document_status(
                document_id,
                user_id,
                "failed",
            )
        except Exception:
            logger.exception(
                "Could not update failed status for document %s.",
                document_id,
            )
