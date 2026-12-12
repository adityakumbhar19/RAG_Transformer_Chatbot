
from pathlib import Path
from typing import Any
from uuid import UUID

from app.rag.chunker import DocumentChunker
from app.rag.document_parser import PDFDocumentParser
from app.rag.embeddings import OpenAIEmbeddingService
from app.rag.keyword_index import UserScopedKeywordIndex
from app.rag.metadata_extractor import metadata_filters
from app.rag.vector_store import (
    get_all_chunks,
    upsert_chunks,
)

# Temporary in-memory index.
# A later step will handle rebuilding it after application restarts.
keyword_index = UserScopedKeywordIndex()


def ingest_pdf(
    path: str | Path,
    document_id: UUID,
    user_id: UUID,
    source: str,
) -> dict[str, int]:
    """
    Parse a PDF, create chunks, generate embeddings and index them.
    """

    parser = PDFDocumentParser()
    chunker = DocumentChunker()
    embedding_service = OpenAIEmbeddingService()

    # 1. Extract page-level text.
    pages = parser.extract_pages(path)

    if not pages:
        raise ValueError(
            "No extractable text found in the PDF. "
            "The document may be empty, scanned, or unreadable."
        )

    # 2. Create chunks with ownership metadata.
    chunks = chunker.chunk_pages(
        pages=pages,
        document_id=document_id,
        user_id=user_id,
        source=source,
    )

    if not chunks:
        raise ValueError("No text chunks were generated from the PDF.")

    # 3. Extract page-level metadata.
    page_metadata: dict[int, dict[str, Any]] = {
        page["page"]: metadata_filters(page["text"])
        for page in pages
    }

    for chunk in chunks:
        page_number = chunk["metadata"]["page"]
        extracted_metadata = page_metadata.get(page_number, {})

        safe_metadata = {
            key: value
            for key, value in extracted_metadata.items()
            if isinstance(value, (str, int, float, bool))
        }

        chunk["metadata"].update(safe_metadata)

    # 4. Generate embeddings.
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_service.embed_texts(texts)

    if len(embeddings) != len(chunks):
        raise RuntimeError(
            "Embedding count does not match generated chunk count."
        )

    # 5. Store chunks in ChromaDB.
    indexed_count = upsert_chunks(
        chunks=chunks,
        embeddings=embeddings,
    )

   
    # 6. Rebuild the BM25 index for this user only.
    user_chunks = get_all_chunks(user_id=user_id)

    keyword_index.build(
        user_id=str(user_id),
        documents=user_chunks,
    )

    return {
        "pages_processed": len(pages),
        "chunks_created": len(chunks),
        "chunks_indexed": indexed_count,
        "keyword_chunks_indexed": len(user_chunks),
    }
