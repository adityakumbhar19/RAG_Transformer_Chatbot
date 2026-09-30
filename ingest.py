"""Usage: python ingest.py            (ingests every PDF in data/pdfs)
          python ingest.py file.pdf   (ingests one file)"""
import sys
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config
from parse import extract_pages
from store import get_collection, embed_documents

splitter = RecursiveCharacterTextSplitter(
    chunk_size=config.CHUNK_SIZE,
    chunk_overlap=config.CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def ingest_pdf(path: Path) -> int:
    col = get_collection()
    col.delete(where={"source": path.name})  # re-ingest safely, no duplicates

    ids, docs, metas = [], [], []
    for page in extract_pages(path):
        for j, chunk in enumerate(splitter.split_text(page["text"])):
            ids.append(f"{path.name}-p{page['page']}-c{j}")
            docs.append(chunk)
            metas.append({"source": path.name, "page": page["page"]})

    if not docs:
        print(f"  ! No text found in {path.name} (scanned? you need OCR)")
        return 0

    col.add(ids=ids, documents=docs, embeddings=embed_documents(docs), metadatas=metas)
    return len(docs)


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]] or sorted(config.PDF_DIR.glob("*.pdf"))
    if not paths:
        print(f"No PDFs found. Put files in {config.PDF_DIR}/")
    for p in paths:
        print(f"Ingesting {p.name} ...")
        print(f"  -> {ingest_pdf(p)} chunks")
