import os
import shutil
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.ingest import ingest_pdf, IndexingCancelled
from app.generate import answer
from app.store import get_collection

# Always the "data" folder inside the project, whatever folder uvicorn was started from
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)


# ---------- keep the index in sync with the data/ folder ----------
def sync_index():
    """Make the data/ folder the source of truth.

    Chunks of PDFs that are no longer in data/ are removed from the index,
    so deleted files disappear from the list and from search results.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    present = {f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")}
    collection = get_collection()
    indexed = {m["source"] for m in collection.get(include=["metadatas"])["metadatas"]}
    for name in indexed - present:
        collection.delete(where={"source": name})


# ---------- indexing runs as a background job ----------
UPLOAD_LOCK = threading.Lock()   # one upload request at a time
JOB_LOCK = threading.Lock()      # protects JOB
JOB = {"state": "idle"}          # idle | running | done | error | cancelled
CANCEL = threading.Event()
WORKER = None


def _set_job(**changes):
    with JOB_LOCK:
        JOB.update(changes)


def _run_job(name, path):
    """Runs in a background thread: index one PDF and record the outcome."""
    def progress(done, total, phase="reading", **extra):
        if phase == "reading":
            _set_job(page=done, total=total, phase=phase, **extra)
        else:
            _set_job(phase=phase)

    try:
        n_chunks = ingest_pdf(path, progress=progress, should_cancel=CANCEL.is_set)
        if n_chunks == 0:
            if os.path.exists(path):
                os.remove(path)
            _set_job(state="error", error="No text could be extracted from this PDF.")
        else:
            _set_job(state="done", chunks=n_chunks)
    except IndexingCancelled:
        if os.path.exists(path):
            os.remove(path)
        _set_job(state="cancelled")
    except Exception as e:
        if os.path.exists(path):
            os.remove(path)
        _set_job(state="error", error=f"{type(e).__name__}: {e}")
    finally:
        _set_job(finished=time.time())


@asynccontextmanager
async def lifespan(app):
    sync_index()  # clean up when the backend starts
    yield


app = FastAPI(title="RAG API", lifespan=lifespan)


class Question(BaseModel):
    question: str
    sources: list[str] | None = None  # optional: limit the search to these files

    # what Swagger (/docs) pre-fills: sources = null means "search all documents"
    model_config = {
        "json_schema_extra": {
            "examples": [{"question": "What is this document about?", "sources": None}]
        }
    }


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    """Save the PDF and start indexing it in the background (returns at once)."""
    global WORKER
    with UPLOAD_LOCK:
        filename = os.path.basename(file.filename or "")
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")

        # a different file was chosen while another one is still indexing:
        # stop the old job first
        if WORKER is not None and WORKER.is_alive():
            CANCEL.set()
            WORKER.join(timeout=60)
            if WORKER.is_alive():
                raise HTTPException(
                    status_code=409,
                    detail="The previous file is still being stopped. Please try again in a moment.",
                )

        os.makedirs(DATA_DIR, exist_ok=True)
        path = os.path.join(DATA_DIR, filename)
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        CANCEL.clear()
        with JOB_LOCK:
            JOB.clear()
            JOB.update(
                state="running", name=filename, size=os.path.getsize(path),
                page=0, total=0, n_ocr=0, ocr_done=0, phase="reading", chunks=0, error=None,
                started=time.time(), finished=None,
            )
        WORKER = threading.Thread(target=_run_job, args=(filename, path), daemon=True)
        WORKER.start()
        return {"file": filename, "status": "started"}


@app.get("/status")
def status():
    """Progress of the current (or last) indexing job."""
    with JOB_LOCK:
        job = dict(JOB)
    started = job.get("started")
    job["elapsed"] = round((job.get("finished") or time.time()) - started, 1) if started else 0
    return job


@app.post("/cancel")
def cancel():
    """Ask the running indexing job to stop (it stops after the current page)."""
    if WORKER is not None and WORKER.is_alive():
        CANCEL.set()
        return {"cancelling": True}
    return {"cancelling": False}


@app.get("/documents")
def documents():
    """List the PDFs that are in data/ AND indexed, with their chunk counts."""
    sync_index()
    res = get_collection().get(include=["metadatas"])
    counts = Counter(m["source"] for m in res["metadatas"])
    return {"documents": [{"name": n, "chunks": c} for n, c in sorted(counts.items())]}


@app.post("/ask")
def ask(q: Question):
    sync_index()
    return answer(q.question, q.sources)