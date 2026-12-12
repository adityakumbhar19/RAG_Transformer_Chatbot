from typing import Any
from uuid import UUID

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings


class DocumentChunker:
    """Split parsed PDF pages into overlapping text chunks."""

    def __init__(self) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def chunk_pages(
        self,
        pages: list[dict[str, Any]],
        document_id: UUID,
        user_id: UUID,
        source: str,
    ) -> list[dict[str, Any]]:
        """Split pages while preserving document ownership and page metadata."""

        chunks = []

        for page_data in pages:
            page_number = page_data["page"]
            page_text = page_data["text"]

            if not page_text.strip():
                continue

            page_chunks = self.splitter.split_text(page_text)

            for chunk_index, chunk_text in enumerate(page_chunks):
                if not chunk_text.strip():
                    continue

                chunks.append({
                    "text": chunk_text,
                    "metadata": {
                        "document_id": str(document_id),
                        "user_id": str(user_id),
                        "source": source,
                        "page": page_number,
                        "chunk_index": chunk_index,
                    },
                })

        return chunks
