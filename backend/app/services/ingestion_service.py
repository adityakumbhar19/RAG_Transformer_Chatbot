
import logging
from pathlib import Path
from uuid import UUID

import psycopg

from app.core.config import settings
from app.repositories.documents import (
    get_document,
    update_document_status,
)
from app.rag.ingestion import ingest_pdf
from app.services.document_storage import get_storage_root

logger = logging.getLogger(__name__)


def run_document_ingestion(
    document_id: str,
    user_id: str,
) -> None:
    """
    Background task that processes one user's uploaded document.

    A fresh database connection is created because this task runs
    after the original HTTP request has returned.
    """

    parsed_document_id = UUID(document_id)
    parsed_user_id = UUID(user_id)

    try:
        with psycopg.connect(
            settings.database_url,
            connect_timeout=5,
        ) as connection:

            document = get_document(
                connection,
                parsed_document_id,
                parsed_user_id,
            )

            if document is None:
                logger.warning(
                    "Document %s was not found for user %s.",
                    document_id,
                    user_id,
                )
                return

            update_document_status(
                connection,
                parsed_document_id,
                parsed_user_id,
                "processing",
            )

            connection.commit()

        storage_root = get_storage_root().resolve()
        pdf_path = (storage_root / document["storage_key"]).resolve()

        if not pdf_path.is_relative_to(storage_root):
            raise ValueError("Invalid document storage path.")

        if not pdf_path.is_file():
            raise FileNotFoundError(
                f"Stored PDF does not exist: {pdf_path}"
            )

        result = ingest_pdf(
            path=pdf_path,
            document_id=parsed_document_id,
            user_id=parsed_user_id,
            source=document["original_filename"],
        )

        with psycopg.connect(
            settings.database_url,
            connect_timeout=5,
        ) as connection:
            update_document_status(
                connection,
                parsed_document_id,
                parsed_user_id,
                "indexed",
            )
            connection.commit()

        logger.info(
            "Document %s indexed successfully: %s",
            document_id,
            result,
        )

    except Exception:
        logger.exception(
            "Ingestion failed for document %s belonging to user %s.",
            document_id,
            user_id,
        )

        try:
            with psycopg.connect(
                settings.database_url,
                connect_timeout=5,
            ) as connection:
                update_document_status(
                    connection,
                    parsed_document_id,
                    parsed_user_id,
                    "failed",
                )
                connection.commit()

        except Exception:
            logger.exception(
                "Could not update failed status for document %s.",
                document_id,
            )
