"""
schemas.py — API request and response shapes.

These Pydantic models define exactly what data comes IN to
each endpoint and what data goes OUT. Pydantic automatically
validates types and gives clear error messages if something
is wrong.

Difference from models.py:
  models.py  = internal app data structures
  schemas.py = what the outside world sends/receives via API
"""

from pydantic import BaseModel, Field
from typing import List, Optional


# ---------------------------------------------------------------------------
# Request schemas (what the API receives)
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    """
    The body of a POST /ask request.

    Example JSON:
        {
            "question": "What is FastAPI?",
            "top_k": 5
        }
    """

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The question to ask the documentation assistant.",
        examples=["What is FastAPI used for?"]
    )

    top_k: Optional[int] = Field(
        default=5,
        ge=1,
        le=20,
        description="How many chunks to retrieve. More = more context but slower."
    )

    source_files: Optional[List[str]] = Field(
        default=None,
        description=(
            "Optional list of ingested filenames to search within. "
            "When set, only chunks from these files are used."
        ),
    )


# ---------------------------------------------------------------------------
# Response schemas (what the API returns)
# ---------------------------------------------------------------------------

class CitationSchema(BaseModel):
    """
    A single source citation included in an answer.

    Example:
        {
            "source_file": "fastapi_docs.pdf",
            "chunk_index": 3,
            "excerpt": "FastAPI is a modern, fast web framework..."
        }
    """

    source_file: str
    # The file this citation came from

    chunk_index: int
    # Which chunk within that file

    excerpt: str
    # A short preview of the chunk text (first 150 characters)

    score: float
    # Relevance score — how closely this chunk matched the question


class AskResponse(BaseModel):
    """
    The response body returned by POST /ask.

    Example:
        {
            "answer": "FastAPI is a modern Python web framework...",
            "citations": [...],
            "model_used": "openai/gpt-oss-20b:free",
            "chunks_retrieved": 5
        }
    """

    answer: str
    # The LLM's answer to the question

    citations: List[CitationSchema]
    # The source chunks that were used to generate the answer

    model_used: str
    # Which LLM model was used (useful for debugging)

    chunks_retrieved: int
    # How many chunks were actually retrieved


class IngestResponse(BaseModel):
    """
    The response body returned by POST /ingest.

    Example:
        {
            "filename": "my_guide.pdf",
            "num_chunks": 42,
            "success": true,
            "message": "Successfully ingested 42 chunks."
        }
    """

    filename: str
    chunks_created: int
    success: bool
    message: str


class HealthResponse(BaseModel):
    """
    The response body returned by GET /health.

    Example:
        {
            "status": "ok",
            "model": "openai/gpt-oss-20b:free",
            "embedding_model": "all-MiniLM-L6-v2"
        }
    """

    status: str
    chat_model: str
    embedding_model: str