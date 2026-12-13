"""Serve the gap-checker as a web API with FastAPI.

Endpoints:
  GET  /health  -> {"status": "ok"}; used by Docker or a load balancer to check the service is up.
  POST /check   -> upload a model document (.pdf, .md or .txt); returns one finding per checklist item.

Design points:
  - The embedding model, checklist and Claude client are loaded once at startup, not per request,
    because loading the model takes seconds.
  - Each request gets its own Chroma collection (unique name), deleted afterwards,
    so two uploads at the same time never mix their passages.
  - /check is a plain `def`, so FastAPI runs it in a worker thread and the blocking
    Claude calls don't freeze the server for other requests.

Run locally from the repo root:
    uvicorn gapchecker.api:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import chromadb
from fastapi import FastAPI, HTTPException, UploadFile

from gapchecker.index import build_index, get_embedder
from gapchecker.ingest import chunk_document
from gapchecker.judge import get_client, judge_item
from gapchecker.retrieve import load_checklist, retrieve

CHECKLIST = os.environ.get("CHECKLIST_PATH", "checklist/SR26-2-Checklist.yaml")
EMBEDDER = os.environ.get("EMBEDDER", "st")
ALLOWED = {".pdf", ".md", ".txt"}
state = {}


@asynccontextmanager
async def lifespan(app):
    state["embedder"] = get_embedder(EMBEDDER)
    state["checklist"] = load_checklist(CHECKLIST)
    state["client"] = get_client()
    yield


app = FastAPI(title="Model Risk Documentation Gap-Checker", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/check")
def check(file: UploadFile, k: int = 4):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, f"File type must be one of {sorted(ALLOWED)}")

    # chunk_document reads from a path, so save the upload to a temporary file first
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file.file.read())
        path = tmp.name

    name = f"doc-{uuid.uuid4().hex}"
    try:
        chunks = chunk_document(path, doc_id=Path(file.filename).stem)
        if not chunks:
            raise HTTPException(422, "No text could be read from the document")
        collection = build_index(chunks, state["embedder"], collection_name=name)
        findings = [judge_item(state["client"], item, retrieve(collection, item, k=k))
                    for item in state["checklist"]]
    finally:
        os.remove(path)
        try:
            chromadb.EphemeralClient().delete_collection(name)
        except Exception:
            pass

    summary = {}
    for f in findings:
        summary[f["result"]] = summary.get(f["result"], 0) + 1
    return {"document": file.filename, "summary": summary, "findings": findings}
