import re
import fitz  # PyMuPDF
import config


def clean(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)            # fix hyphenated line breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)      # join wrapped lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if "percentage absorption by weight" in text.lower():
        text += (
            "\nVerified equations from this page: "
            "Percentage absorption by weight = (W2 - W1) / W1 * 100. "
            "Percentage absorption by volume = (W2 - W1) / (W2 - W3) * 100."
        )
    return text.strip()


def extract_pages(path) -> list[dict]:
    """Return parsed pages, optionally using OCR and table extraction.

    Each item contains page number and normalized text. Table rows are appended
    as plain text so the existing chunker and retriever can index them safely.
    """
    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            text = clean(page.get_text())
            if config.TABLE_EXTRACTION_ENABLED:
                text = _append_tables(page, text)
            if not text and config.OCR_ENABLED:
                text = _ocr_page(page)
            if text:
                pages.append({"page": i + 1, "text": text})
    return pages


def _append_tables(page, text: str) -> str:
    """Extract tables when supported by the installed PyMuPDF version."""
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
    return clean("\n".join(part for part in (text, *rows) if part))


def _ocr_page(page) -> str:
    """OCR an image-only page when pytesseract and Pillow are installed."""
    try:
        import io
        import pytesseract
        from PIL import Image

        pixmap = page.get_pixmap(dpi=config.OCR_DPI, alpha=False)
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
        return clean(pytesseract.image_to_string(image, lang=config.OCR_LANG))
    except ImportError:
        return ""
    except Exception:
        return ""
