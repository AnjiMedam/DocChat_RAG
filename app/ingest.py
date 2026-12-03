import os
import numpy as np

try:
    import pymupdf as fitz  # newer package name
except ImportError:
    import fitz  # PyMuPDF (older name)

from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.store import get_embedder, get_collection

_ocr_reader = None


class IndexingCancelled(Exception):
    """Raised when the user cancels indexing while it is running."""


def get_ocr_reader():
    """Load the OCR model once (Telugu + English)."""
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(["te", "en"], gpu=False)
    return _ocr_reader


def load_pdf(path, progress=None, should_cancel=None):
    """Return a list of (page_number, text). Uses OCR for image-only pages.

    progress(done_pages, total_pages, phase) is called after every page.
    should_cancel() is checked before every page; if it returns True,
    IndexingCancelled is raised.
    """
    pages = []
    doc = fitz.open(path)
    total = len(doc)
    if progress:
        progress(0, total, "reading")

    for i, page in enumerate(doc, start=1):
        if should_cancel and should_cancel():
            raise IndexingCancelled()

        text = page.get_text().strip()

        if len(text) < 30:  # almost no text -> scanned/image page -> OCR
            pix = page.get_pixmap(dpi=200, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            lines = get_ocr_reader().readtext(img, detail=0, paragraph=True)
            text = "\n".join(lines)
            print(f"  page {i}/{total}: OCR -> {len(text)} chars")
        else:
            print(f"  page {i}/{total}: text -> {len(text)} chars")

        if text.strip():
            pages.append((i, text))
        if progress:
            progress(i, total, "reading")
    return pages


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def ingest_pdf(path, progress=None, should_cancel=None):
    file_name = os.path.basename(path)
    ids, docs, metas = [], [], []

    for page_num, text in load_pdf(path, progress, should_cancel):
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{file_name}-p{page_num}-c{i}")
            docs.append(chunk)
            metas.append({"source": file_name, "page": page_num})

    if not docs:
        return 0

    if should_cancel and should_cancel():
        raise IndexingCancelled()
    if progress:
        progress(None, None, "saving")

    embeddings = get_embedder().encode(docs).tolist()
    get_collection().upsert(
        ids=ids, documents=docs, embeddings=embeddings, metadatas=metas
    )
    return len(docs)


if __name__ == "__main__":
    for name in os.listdir("data"):
        if name.lower().endswith(".pdf"):
            print(f"Ingesting {name} ...")
            n = ingest_pdf(os.path.join("data", name))
            print(f"{name}: {n} chunks stored")