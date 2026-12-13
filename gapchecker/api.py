"""Serve the gap-checker as a web API with FastAPI (same structure as the credit risk API).

Endpoints:
  GET  /health -> is the service up and are the embedder, checklist and Claude client loaded?
  POST /check  -> upload a model document (.pdf, .md or .txt); returns one finding per checklist item.

Design points:
  - The embedder, checklist and Claude client are loaded once at startup (lifespan),
    not per request, because loading the embedding model takes seconds.
  - Each request gets its own Chroma collection (unique name), deleted afterwards,
    so two uploads at the same time never mix their passages.
  - /check is a plain `def`, so FastAPI runs it in a worker thread and the slow
    Claude calls don't block other requests.

Run from the repo root:
    uvicorn gapchecker.api:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""
import os
import tempfile
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import chromadb
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from gapchecker.index import build_index, get_embedder
from gapchecker.ingest import chunk_document
from gapchecker.judge import get_client, judge_item
from gapchecker.retrieve import load_checklist, retrieve

CHECKLIST_PATH = Path(__file__).parent.parent / "checklist" / "SR26-2-Checklist.yaml"
ALLOWED_TYPES = {".pdf", ".md", ".txt"}

embedder = None
checklist = None
client = None


@asynccontextmanager
async def lifespan(app):
    global embedder, checklist, client
    embedder = get_embedder()
    checklist = load_checklist(CHECKLIST_PATH)
    client = get_client()
    yield


app = FastAPI(
    title="Model Risk Documentation Gap-Checker",
    description="Checks a model document against an SR 26-2 checklist using RAG and Claude",
    lifespan=lifespan,
    version="1.0.0"
)


class Evidence(BaseModel):
    section: str
    page: int


class Finding(BaseModel):
    id: str
    title: str
    result: str
    reason: str
    quote: str
    quote_verified: bool
    evidence: list[Evidence]


class CheckOutput(BaseModel):
    document: str
    summary: dict[str, int]
    findings: list[Finding]
    timestamp: str


@app.get("/health")
def health_check():
    loaded = embedder is not None and checklist is not None and client is not None
    return {"status": "healthy", "model_loaded": loaded, "timestamp": datetime.now().isoformat()}


@app.post("/check", response_model=CheckOutput)
def check(file: UploadFile):
    if embedder is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail=f"File type must be one of {sorted(ALLOWED_TYPES)}")

    # chunk_document reads from a path, so save the upload to a temporary file first
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file.file.read())
        path = tmp.name
    collection_name = f"doc-{uuid.uuid4().hex}"

    try:
        chunks = chunk_document(path, doc_id=Path(file.filename).stem)
        if not chunks:
            raise HTTPException(status_code=422, detail="No text could be read from the document.")
        collection = build_index(chunks, embedder, collection_name=collection_name)
        findings = [judge_item(client, item, retrieve(collection, item)) for item in checklist]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Check error: {str(e)}")
    finally:
        os.remove(path)
        try:
            chromadb.EphemeralClient().delete_collection(collection_name)
        except Exception:
            pass  # the collection was never created

    return CheckOutput(
        document=file.filename,
        summary=dict(Counter(f["result"] for f in findings)),
        findings=findings,
        timestamp=datetime.now().isoformat()
    )


if __name__ == "__main__":
    uvicorn.run("gapchecker.api:app", host="0.0.0.0", port=8000, reload=True)
