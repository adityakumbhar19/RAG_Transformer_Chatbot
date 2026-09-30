import re
import fitz  # PyMuPDF


def clean(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)            # fix hyphenated line breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)      # join wrapped lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(path) -> list[dict]:
    """Return [{'page': 1, 'text': '...'}, ...]. Empty pages (e.g. scans) are skipped."""
    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            text = clean(page.get_text())
            if text:
                pages.append({"page": i + 1, "text": text})
    return pages
