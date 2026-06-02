"""
main.py — FastAPI application and route definitions.

This is the entry point of the web application.
It creates the FastAPI app, registers all endpoints,
and connects HTTP requests to the pipeline functions
we built in ingest.py, chunking.py, embeddings.py,
retrieval.py, and qa.py.

Endpoints:
  GET  /health   — Check the app is running
  POST /ingest   — Upload and process a document
  POST /ask      — Ask a question about ingested documents
"""

import os
import shutil
import asyncio
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.schemas import HealthResponse, IngestResponse, AskRequest, AskResponse
from app.ingest import load_document
from app.chunking import chunk_document
from app.embeddings import embed_chunks, save_embeddings, get_embedding_model
from app.qa import answer_question
from app.retrieval import warm_index_cache, invalidate_index_cache
from app.utils import is_supported_file


# ---------------------------------------------------------------------------
# Lifespan — runs on startup and shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Code here runs ONCE when the app starts up.

    We pre-load the embedding model so the first request
    is not slow. Without this, the first /ingest or /ask
    call would have to wait ~1 second for the model to load.
    """

    print("Starting up RAG Documentation Assistant...")

    # Pre-load the embedding model into memory
    print("Pre-loading embedding model...")
    get_embedding_model()

    # Make sure output directory exists
    os.makedirs(settings.processed_data_dir, exist_ok=True)
    os.makedirs("data/raw", exist_ok=True)

    try:
        warm_index_cache()
        print("✓ Search index ready")
    except FileNotFoundError:
        print("  (no documents ingested yet)")
    except Exception as e:
        print(f"  ⚠ Could not pre-load search index: {e}")

    print("✓ App ready!")
    print(f"  Chat model:      {settings.openrouter_chat_model}")
    print(f"  Embedding model: {settings.embedding_model}")
    print(f"  Data directory:  {settings.processed_data_dir}")

    yield  # App runs here

    # Code after yield runs on shutdown (cleanup if needed)
    print("Shutting down...")


# ---------------------------------------------------------------------------
# Create the FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="RAG Technical Documentation Assistant",
    description=(
        "Upload technical documents and ask questions about them. "
        "Answers are grounded in your documents with source citations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Check app health",
    tags=["System"],
)
def health_check():
    """
    Returns the health status of the application.

    Use this to verify the app is running and to see
    which models are configured.
    """

    return HealthResponse(
        status="ok",
        chat_model=settings.openrouter_chat_model,
        embedding_model=settings.embedding_model,
    )


# ---------------------------------------------------------------------------
# Ingest pipeline (runs in a thread so /ask stays responsive)
# ---------------------------------------------------------------------------

def _run_ingest_pipeline(raw_path: str, filename: str) -> IngestResponse:
    print(f"\n[Ingest] Processing: {filename}")
    text = load_document(raw_path)
    print(f"[Ingest] Extracted {len(text):,} characters")

    chunks = chunk_document(text, filename)
    chunks, embeddings = embed_chunks(chunks)
    save_embeddings(chunks, embeddings, settings.processed_data_dir)
    invalidate_index_cache()
    warm_index_cache()

    print(f"[Ingest] ✓ Done: {filename} → {len(chunks)} chunks")
    return IngestResponse(
        filename=filename,
        chunks_created=len(chunks),
        success=True,
        message=f"Successfully ingested '{filename}' into {len(chunks)} chunks.",
    )


# ---------------------------------------------------------------------------
# POST /ingest
# ---------------------------------------------------------------------------

@app.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Upload and ingest a document",
    tags=["Documents"],
)
async def ingest_document(file: UploadFile = File(...)):
    """
    Upload a PDF, TXT, or Markdown file to be ingested.

    The file will be:
      1. Saved temporarily to data/raw/
      2. Text extracted from it
      3. Split into chunks
      4. Embedded and saved to data/processed/

    After ingestion, the document is available for /ask queries.
    """

    # --- Validate file type ---
    if not is_supported_file(file.filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file type: '{file.filename}'. "
                f"Supported types are: .pdf, .txt, .md"
            ),
        )

    # --- Validate filename exists ---
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File has no name. Please upload a named file.",
        )

    # --- Save uploaded file to data/raw/ ---
    raw_path = os.path.join("data", "raw", file.filename)

    try:
        with open(raw_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file: {str(e)}",
        )

    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            partial(_run_ingest_pipeline, raw_path, file.filename),
        )

    except ValueError as e:
        # Known errors (empty file, bad format, etc.)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )
    except Exception as e:
        # Unexpected errors
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}",
        )


# ---------------------------------------------------------------------------
# POST /ask
# ---------------------------------------------------------------------------

@app.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question about ingested documents",
    tags=["QA"],
)
def ask(request: AskRequest):
    """
    Ask a question and get an answer grounded in your documents.

    The answer will include:
      - The LLM's response, based only on ingested documents
      - Citations showing which document chunks were used
      - The model used and number of chunks retrieved

    If no relevant documents are found, returns an
    'insufficient context' message instead of guessing.
    """

    try:
        response = answer_question(
            question=request.question,
            top_k=request.top_k,
            source_files=request.source_files,
        )
        return response

    except FileNotFoundError as e:
        # No documents ingested yet
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"{str(e)} "
                f"Please ingest at least one document using POST /ingest first."
            ),
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except TimeoutError as e:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"QA pipeline failed: {str(e)}",
        )


# ---------------------------------------------------------------------------
# GET / — friendly root message
# ---------------------------------------------------------------------------
# Mount static files folder
app.mount("/static", StaticFiles(directory="app/static"), name="static")

@app.get("/", tags=["System"])
def root():
    """Serve the frontend UI."""
    return FileResponse("app/static/index.html")