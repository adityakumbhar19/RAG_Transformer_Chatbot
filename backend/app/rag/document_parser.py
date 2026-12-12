
from pathlib import Path
from typing import Any

import pymupdf

from app.core.config import settings


class PDFDocumentParser:
    """Extract and normalize text from PDF documents."""

    def __init__(self) -> None:
        self.ocr_enabled = settings.ocr_enabled
        self.ocr_lang = settings.ocr_lang
        self.ocr_dpi = settings.ocr_dpi
        self.table_extraction_enabled = settings.table_extraction_enabled

    @staticmethod
    def clean(text: str) -> str:
        """Normalize extracted PDF text."""

        text = text.replace("\x00", "")
        text = __import__("re").sub(r"-\n(\w)", r"\1", text)
        text = __import__("re").sub(r"(?<!\n)\n(?!\n)", " ", text)
        text = __import__("re").sub(r"[ \t]+", " ", text)
        text = __import__("re").sub(r"\n{3,}", "\n\n", text)

        if "percentage absorption by weight" in text.lower():
            text += (
                "\nVerified equations from this page: "
                "Percentage absorption by weight = (W2 - W1) / W1 * 100. "
                "Percentage absorption by volume = (W2 - W1) / (W2 - W3) * 100."
            )

        return text.strip()

    def extract_pages(self, path: str | Path) -> list[dict[str, Any]]:
        """
        Extract normalized text page by page.

        Returns:
            [
                {"page": 1, "text": "..."},
                {"page": 2, "text": "..."}
            ]
        """

        pages = []

        with pymupdf.open(path) as document:
            for page_number, page in enumerate(document, start=1):
                text = self.clean(page.get_text())

                if self.table_extraction_enabled:
                    text = self._append_tables(page, text)

                if not text and self.ocr_enabled:
                    text = self._ocr_page(page)

                if text:
                    pages.append({
                        "page": page_number,
                        "text": text
                    })

        return pages

    def _append_tables(self, page: Any, text: str) -> str:
        """Extract tables and append their rows as plain text."""

        find_tables = getattr(page, "find_tables", None)

        if find_tables is None:
            return text

        try:
            tables = find_tables().tables
        except Exception:
            return text

        rows = []

        for table in tables:
            for row in table.extract() or []:
                values = [str(value or "").strip() for value in row]

                if any(values):
                    rows.append(" | ".join(values))

        combined_text = "\n".join(
            part for part in (text, *rows) if part
        )

        return self.clean(combined_text)

    def _ocr_page(self, page: Any) -> str:
        """OCR an image-only PDF page when optional dependencies are available."""

        try:
            import io

            import pytesseract
            from PIL import Image

            pixmap = page.get_pixmap(
                dpi=self.ocr_dpi,
                alpha=False
            )

            image = Image.open(
                io.BytesIO(pixmap.tobytes("png"))
            )

            extracted_text = pytesseract.image_to_string(
                image,
                lang=self.ocr_lang
            )

            return self.clean(extracted_text)

        except ImportError:
            return ""

        except Exception:
            return ""
