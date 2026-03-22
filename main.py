"""
DocuMind AI - FastAPI Backend
Main application entrypoint with all API endpoints.

Endpoints:
  POST /upload   - Upload a PDF file
  POST /process  - Run the full processing pipeline on an uploaded file
  GET  /search   - Semantic search across stored documents
  GET  /docs/{doc_id} - Get processed metadata for a document
  GET  /documents - List all processed documents
  GET  /stats    - Collection statistics
  DELETE /docs/{doc_id} - Remove a document from the store
"""

import asyncio
import logging
import os
import sys
import uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("documind.log", mode="a", encoding="utf-8")
    ]
)
logger = logging.getLogger(__name__)

# ── Path setup ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.resolve()
UPLOADS_DIR = BASE_DIR / "uploads"
CHROMA_DIR = BASE_DIR / "chroma_db"
FRONTEND_DIR = BASE_DIR / "frontend"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# ── Windows-specific paths (edit if Tesseract/Poppler are installed) ───────────
# Set TESSERACT_CMD and POPPLER_PATH env vars OR edit these defaults:
TESSERACT_CMD = os.environ.get(
    "TESSERACT_CMD",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
POPPLER_PATH = os.environ.get(
    "POPPLER_PATH",
    r"C:\poppler\Library\bin"
)

# Only pass paths that actually exist to avoid breaking fallback mode
if not Path(TESSERACT_CMD).exists():
    logger.warning(f"Tesseract not found at {TESSERACT_CMD}. Will use PyPDF2 fallback.")
    TESSERACT_CMD = None

if not Path(POPPLER_PATH).exists():
    logger.warning(f"Poppler not found at {POPPLER_PATH}. OCR may fail for image-based PDFs.")
    POPPLER_PATH = None

# ── Lazy pipeline initialization ───────────────────────────────────────────────
_pipeline = None

def get_pipeline():
    """Return cached pipeline instance (loads model on first call)."""
    global _pipeline
    if _pipeline is None:
        from pipeline import DocumentPipeline
        logger.info("Creating DocumentPipeline instance...")
        _pipeline = DocumentPipeline(
            tesseract_cmd=TESSERACT_CMD,
            poppler_path=POPPLER_PATH,
            chroma_dir=str(CHROMA_DIR),
        )
        logger.info("DocumentPipeline instance ready.")
    return _pipeline

# ── In-memory document registry ────────────────────────────────────────────────
# Maps upload_id → {filename, path, processed, result}
doc_registry: dict[str, dict] = {}

# ── Thread pool for CPU-heavy pipeline work ────────────────────────────────────
_executor = ThreadPoolExecutor(max_workers=2)

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="DocuMind AI",
    description="Autonomous Multi-Agent Document Processing Pipeline",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend assets (CSS, JS) and the full frontend dir
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ── Request/Response models ────────────────────────────────────────────────────

class ProcessRequest(BaseModel):
    upload_id: str
    doc_id: str = None  # optional custom ID; defaults to filename stem


class SearchResponse(BaseModel):
    query: str
    results: list
    total_results: int


# ── Health check ───────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {"service": "DocuMind AI", "status": "running", "version": "1.0.0"}


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "healthy"}


# ── Frontend ───────────────────────────────────────────────────────────────────

@app.get("/ui", tags=["UI"])
async def serve_ui():
    """Serve the HTML frontend."""
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return JSONResponse({"message": "Frontend not found. Access API docs at /api/docs"})


# ── Upload ─────────────────────────────────────────────────────────────────────

@app.post("/upload", tags=["Pipeline"], summary="Upload a PDF document")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF file to the server.

    Returns an `upload_id` that you use in the `/process` endpoint.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    file_size = 0
    upload_id = str(uuid.uuid4())
    safe_name = f"{upload_id}_{file.filename}"
    save_path = UPLOADS_DIR / safe_name

    try:
        content = await file.read()
        file_size = len(content)

        if file_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if file_size > 50 * 1024 * 1024:  # 50 MB limit
            raise HTTPException(status_code=413, detail="File exceeds 50 MB limit.")

        with open(save_path, "wb") as f:
            f.write(content)

        doc_registry[upload_id] = {
            "upload_id": upload_id,
            "filename": file.filename,
            "path": str(save_path),
            "file_size_bytes": file_size,
            "processed": False,
            "result": None
        }

        logger.info(f"Uploaded: {file.filename}  ({file_size} bytes)  upload_id={upload_id}")

        return {
            "upload_id": upload_id,
            "filename": file.filename,
            "file_size_bytes": file_size,
            "message": "File uploaded successfully. Call POST /process to start the pipeline."
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


# ── Process ────────────────────────────────────────────────────────────────────

@app.post("/process", tags=["Pipeline"], summary="Run the processing pipeline")
async def process_document(req: ProcessRequest):
    """
    Run the full DocuMind pipeline on a previously uploaded PDF:
    OCR → Cleaning → PII Redaction → Chunking → Embedding → ChromaDB
    
    Runs in a thread pool so the event loop stays free (non-blocking).
    """
    entry = doc_registry.get(req.upload_id)
    if not entry:
        raise HTTPException(
            status_code=404,
            detail=f"upload_id '{req.upload_id}' not found. Please upload a file first."
        )

    pdf_path = entry["path"]
    if not Path(pdf_path).exists():
        raise HTTPException(status_code=404, detail="Uploaded file not found on disk.")

    doc_id = req.doc_id or Path(entry["filename"]).stem

    try:
        pipeline = get_pipeline()
        # Run CPU-heavy pipeline in thread pool to avoid blocking the event loop
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            _executor,
            lambda: pipeline.process(pdf_path=pdf_path, doc_id=doc_id)
        )

        entry["processed"] = True
        entry["doc_id"] = doc_id
        entry["result"] = result

        return result

    except Exception as e:
        logger.error(f"Pipeline error for upload_id={req.upload_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")


# ── Search ─────────────────────────────────────────────────────────────────────

@app.get("/search", tags=["Search"], summary="Semantic search over stored documents")
async def search_documents(
    q: str = Query(..., description="Natural language search query"),
    top_k: int = Query(5, ge=1, le=20, description="Number of results to return"),
    doc_id: str = Query(None, description="Restrict search to a specific document ID")
):
    """
    Embed the query and retrieve the most semantically similar text chunks
    from ChromaDB.
    """
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        pipeline = get_pipeline()
        result = pipeline.search(query=q, top_k=top_k, doc_id=doc_id)
        return result

    except Exception as e:
        logger.error(f"Search error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")


# ── Document Management ────────────────────────────────────────────────────────

@app.get("/documents", tags=["Documents"], summary="List all processed documents")
async def list_documents():
    """Return all doc_ids currently stored in ChromaDB."""
    try:
        pipeline = get_pipeline()
        docs = pipeline.store.list_documents()
        return {"documents": docs, "total": len(docs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/docs/{doc_id}", tags=["Documents"], summary="Get full document text")
async def get_document(doc_id: str):
    """Retrieve the full reconstructed and redacted text of a specific document."""
    try:
        pipeline = get_pipeline()
        doc = pipeline.store.get_document(doc_id)
        if not doc.get("text"):
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return doc
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/analytics", tags=["Documents"], summary="Global PII Analytics")
async def get_analytics():
    """Get global PII analytics and statistics across all documents in ChromaDB."""
    try:
        pipeline = get_pipeline()
        return pipeline.store.get_analytics()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", tags=["Documents"], summary="Vector store statistics")
async def get_stats():
    """Return ChromaDB collection statistics."""
    try:
        pipeline = get_pipeline()
        return pipeline.store.collection_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/docs/{doc_id}", tags=["Documents"], summary="Delete a document")
async def delete_document(doc_id: str):
    """Remove all chunks for the given doc_id from ChromaDB."""
    try:
        pipeline = get_pipeline()
        result = pipeline.store.delete_document(doc_id)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
