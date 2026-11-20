"""Usage: python ingest.py            (ingests every PDF in data/pdfs)
          python ingest.py file.pdf   (ingests one file)"""
import sys
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config
from parse import extract_pages
import redis_cache
from query_filters import metadata_filters
from store import get_collection, embed_documents

splitter = RecursiveCharacterTextSplitter(
    chunk_size=config.CHUNK_SIZE,
    chunk_overlap=config.CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def ensure_metadata_current() -> int:
    """Re-ingest indexed PDFs once when the metadata extraction schema changes."""
    col = get_collection()
    metadata = col.metadata or {}
    if metadata.get("cognis_metadata_schema") == config.METADATA_SCHEMA_VERSION:
        return 0

    sources = {
        item.get("source")
        for item in (col.get(include=["metadatas"]).get("metadatas") or [])
        if item and item.get("source")
    }
    refreshed = 0
    for source in sorted(sources):
        path = config.PDF_DIR / source
        if path.exists():
            ingest_pdf(path)
            refreshed += 1
    updated_metadata = dict(metadata)
    updated_metadata["cognis_metadata_schema"] = config.METADATA_SCHEMA_VERSION
    col.modify(metadata=updated_metadata)
    return refreshed


def ingest_pdf(path: Path, progress_cb=None) -> int:
    """Parses, chunks, embeds, and stores one PDF.

    progress_cb(stage, current, total) is called during long steps so a UI
    can show real progress on big, many-page files instead of one frozen
    spinner. stage is one of: "pages", "embed", "done".
    """
    col = get_collection()
    col.delete(where={"source": path.name})  # re-ingest safely, no duplicates
    redis_cache.bump_corpus_version()

    pages = extract_pages(path)
    ids, docs, metas = [], [], []
    for i, page in enumerate(pages):
        page_metadata = metadata_filters(page["text"])
        for j, chunk in enumerate(splitter.split_text(page["text"])):
            ids.append(f"{path.name}-p{page['page']}-c{j}")
            docs.append(chunk)
            metas.append({
                "source": path.name,
                "page": page["page"],
                **page_metadata,
            })
        if progress_cb:
            progress_cb("pages", i + 1, len(pages))

    if not docs:
        from rag import refresh_keyword_index

        refresh_keyword_index()
        if progress_cb:
            progress_cb("done", 0, 0)
        print(f"  ! No text found in {path.name} (scanned? you need OCR)")
        return 0

    def _embed_progress(done, total):
        if progress_cb:
            progress_cb("embed", done, total)

    embeddings = embed_documents(docs, progress_cb=_embed_progress)
    col.add(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)
    from rag import refresh_keyword_index

    refresh_keyword_index()
    redis_cache.bump_corpus_version()

    if progress_cb:
        progress_cb("done", len(docs), len(docs))
    return len(docs)


def ingest_records(records, progress_cb=None) -> int:
    """Index normalized connector records using the same retrieval pipeline."""
    records = list(records)
    if not records:
        return 0
    col = get_collection()
    ids, docs, metas = [], [], []
    for index, record in enumerate(records):
        source = str(record.source)
        ids.append(f"{source}-record-{index}")
        docs.append(record.text)
        metas.append({"source": source, **record.metadata})
    embeddings = embed_documents(docs, progress_cb=progress_cb)
    col.upsert(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)
    from rag import refresh_keyword_index

    refresh_keyword_index()
    redis_cache.bump_corpus_version()
    return len(docs)


def ingest_configured_sql_source() -> int:
    """Index the optional read-only SQL source configured in environment variables."""
    from connectors import configured_sql_connector

    connector = configured_sql_connector()
    return ingest_records(connector.fetch()) if connector else 0


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]] or sorted(config.PDF_DIR.glob("*.pdf"))
    if not paths:
        print(f"No PDFs found. Put files in {config.PDF_DIR}/")

    def _cli_progress(stage, current, total):
        if stage == "pages":
            print(f"  parsing page {current}/{total}", end="\r")
        elif stage == "embed":
            print(f"  embedding batch {current}/{total}", end="\r")

    for p in paths:
        print(f"Ingesting {p.name} ...")
        n = ingest_pdf(p, progress_cb=_cli_progress)
        print(f"  -> {n} chunks" + " " * 20)