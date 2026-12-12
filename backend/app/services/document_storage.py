import hashlib
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import HTTPException, UploadFile, status

from app.core.config import settings


CHUNK_SIZE = 1024 * 1024  # 1 MB


def get_storage_root() -> Path:
    """
    Resolve the configured PDF storage directory relative to
    the project root when a relative path is configured.
    """

    configured_path = Path(settings.pdf_storage_path)

    if configured_path.is_absolute():
        return configured_path.resolve()

    project_root = Path(__file__).resolve().parents[3]
    return (project_root / configured_path).resolve()


def get_user_storage_dir(user_id: UUID) -> Path:
    """Return the storage directory belonging to one user."""

    root = get_storage_root()
    user_dir = (root / str(user_id)).resolve()

    if not user_dir.is_relative_to(root):
        raise RuntimeError("Invalid storage directory.")

    user_dir.mkdir(parents=True, exist_ok=True)

    return user_dir


async def save_pdf(
    upload: UploadFile,
    user_id: UUID,
) -> dict:
    """
    Validate and save an uploaded PDF using chunked file writing.

    Returns document ID, original filename, storage key,
    file size, and SHA-256 hash.
    """

    original_filename = Path(upload.filename or "").name.strip()

    if not original_filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A valid filename is required.",
        )

    if len(original_filename) > 255:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename cannot exceed 255 characters.",
        )

    if Path(original_filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are allowed.",
        )

    if upload.content_type not in {
        "application/pdf",
        "application/octet-stream",
    }:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid content type. Upload a PDF file.",
        )

    document_id = uuid4()
    user_dir = get_user_storage_dir(user_id)

    storage_key = f"{user_id}/{document_id}.pdf"
    destination = (user_dir / f"{document_id}.pdf").resolve()

    if not destination.is_relative_to(user_dir):
        raise RuntimeError("Invalid document storage path.")

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    total_bytes = 0
    hasher = hashlib.sha256()
    first_chunk = True

    try:
        with destination.open("wb") as file:
            while True:
                chunk = await upload.read(CHUNK_SIZE)

                if not chunk:
                    break

                if first_chunk:
                    first_chunk = False

                    if not chunk.startswith(b"%PDF-"):
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail="The uploaded file is not a valid PDF.",
                        )

                total_bytes += len(chunk)

                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=(
                            f"File exceeds the maximum upload size "
                            f"of {settings.max_upload_size_mb} MB."
                        ),
                    )

                hasher.update(chunk)
                file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file is empty.",
            )

        return {
            "id": document_id,
            "original_filename": original_filename,
            "storage_key": storage_key,
            "file_size_bytes": total_bytes,
            "sha256": hasher.hexdigest(),
        }

    except Exception:
        destination.unlink(missing_ok=True)
        raise

    finally:
        await upload.close()


def delete_stored_file(storage_key: str) -> None:
    """Delete a stored file without allowing paths outside storage root."""

    root = get_storage_root()
    file_path = (root / storage_key).resolve()

    if not file_path.is_relative_to(root):
        raise RuntimeError("Invalid storage path.")

    file_path.unlink(missing_ok=True)