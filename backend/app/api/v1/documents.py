from pathlib import Path
from uuid import UUID
from app.core.config import settings
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)
from psycopg import Connection

from app.core.dependencies import get_current_user
from app.db.session import get_db
from app.repositories.documents import (
    create_document,
    delete_document,
    get_document,
    list_documents,
)
from app.schemas.documents import (
    DocumentListResponse,
    DocumentResponse,
)
from app.services.document_storage import (
    delete_stored_file,
    save_pdf,
)

from fastapi import BackgroundTasks

from app.repositories.documents import update_document_status
from app.services.ingestion_service import run_document_ingestion


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
    connection: Connection = Depends(get_db),
):
    """Upload a PDF for the currently authenticated user."""

    user_id = UUID(current_user["id"])

    saved_file = await save_pdf(file, user_id)

    try:
        document = create_document(
            connection=connection,
            document_id=saved_file["id"],
            user_id=user_id,
            original_filename=saved_file["original_filename"],
            storage_key=saved_file["storage_key"],
            file_size_bytes=saved_file["file_size_bytes"],
            sha256=saved_file["sha256"],
        )

        # Commit now so a database commit failure can trigger file cleanup.
        connection.commit()

    except Exception:
        delete_stored_file(saved_file["storage_key"])
        raise

    return document


@router.get(
    "",
    response_model=DocumentListResponse,
)
def get_documents(
    current_user: dict = Depends(get_current_user),
    connection: Connection = Depends(get_db),
):
    """List documents belonging to the currently authenticated user."""

    user_id = UUID(current_user["id"])

    documents = list_documents(
        connection=connection,
        user_id=user_id,
    )

    return {
        "documents": documents,
        "total": len(documents),
    }


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
)
def get_document_details(
    document_id: UUID,
    current_user: dict = Depends(get_current_user),
    connection: Connection = Depends(get_db),
):
    """Get details of one document owned by the current user."""

    user_id = UUID(current_user["id"])

    document = get_document(
        connection=connection,
        document_id=document_id,
        user_id=user_id,
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return document


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def remove_document(
    document_id: UUID,
    current_user: dict = Depends(get_current_user),
    connection: Connection = Depends(get_db),
):
    """Delete a document owned by the currently authenticated user."""

    user_id = UUID(current_user["id"])

    storage_key = delete_document(
        connection=connection,
        document_id=document_id,
        user_id=user_id,
    )

    if storage_key is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    # Commit the database deletion before deleting the physical file.
    connection.commit()

    delete_stored_file(storage_key)

    return None

# @router.post(
#     "/{document_id}/ingest",
#     status_code=status.HTTP_202_ACCEPTED,
#     summary="Start PDF ingestion",
#     description="Extract, chunk, embed, and index an uploaded PDF.",
# )
# def start_document_ingestion(
#     document_id: UUID,
#     background_tasks: BackgroundTasks,
#     current_user: dict = Depends(get_current_user),
#     connection: Connection = Depends(get_db),
# ):
#     document = get_document(
#         connection,
#         document_id,
#         current_user["id"],
#     )

#     if document is None:
#         raise HTTPException(
#             status_code=404,
#             detail="Document not found.",
#         )

#     if document["status"] == "processing":
#         raise HTTPException(
#             status_code=409,
#             detail="Document ingestion is already in progress.",
#         )

#     connection.execute(
#         """
#         UPDATE documents
#         SET status = 'processing',
#             updated_at = CURRENT_TIMESTAMP
#         WHERE id = %s AND user_id = %s
#         """,
#         (document_id, current_user["id"]),
#     )
#     connection.commit()

#     background_tasks.add_task(
#         ingest_document_task,
#         document_id,
#         current_user["id"],
#     )

#     return {
#         "message": "Document ingestion started.",
#         "document_id": str(document_id),
#         "status": "processing",
#     }

@router.post(
    "/{document_id}/ingest",
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Documents"],
)
def start_document_ingestion(
    document_id: UUID,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user),
    connection: Connection = Depends(get_db),
):
    """Start background ingestion for an authenticated user's document."""

    document = get_document(
        connection,
        document_id,
        current_user["id"],
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    if document["status"] == "processing":
        raise HTTPException(
            status_code=409,
            detail="Document is already being processed.",
        )

    updated = update_document_status(
        connection,
        document_id,
        current_user["id"],
        "processing",
    )

    if not updated:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    connection.commit()

    background_tasks.add_task(
        run_document_ingestion,
        str(document_id),
        str(current_user["id"]),
    )

    return {
        "message": "Document ingestion started.",
        "document_id": str(document_id),
        "status": "processing",
    }
