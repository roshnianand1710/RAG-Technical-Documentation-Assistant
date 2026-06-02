"""
models.py — Internal data structures.

These are the core data shapes used inside the application.
They are NOT the API request/response shapes (those live in schemas.py).
They represent things like a text chunk or a retrieval result.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DocumentChunk:
    """
    Represents one chunk of text extracted from a document.

    When we split a document into pieces, each piece becomes
    a DocumentChunk. We store the text, where it came from,
    and which chunk number it is within its source file.

    Example:
        chunk = DocumentChunk(
            chunk_id="my_guide.pdf_chunk_3",
            source_file="my_guide.pdf",
            chunk_index=3,
            text="FastAPI is a modern web framework..."
        )
    """

    chunk_id: str
    # A unique ID for this chunk, e.g. "my_guide.pdf_chunk_3"

    source_file: str
    # The name of the file this chunk came from, e.g. "my_guide.pdf"

    chunk_index: int
    # Which chunk number this is within the file (0, 1, 2, ...)

    text: str
    # The actual text content of this chunk

    char_start: int = 0
    # Character position where this chunk starts in the original document

    char_end: int = 0
    # Character position where this chunk ends in the original document


@dataclass
class RetrievedChunk:
    """
    Represents a chunk that was retrieved during a search.

    When a user asks a question, we search for the most relevant
    chunks. Each result comes back as a RetrievedChunk, which
    includes the original chunk plus a similarity score.

    Higher score = more relevant to the question.
    """

    chunk: DocumentChunk
    # The original chunk that was retrieved

    score: float
    # How similar this chunk is to the question (0.0 to 1.0)
    # Closer to 1.0 means more relevant


@dataclass
class IngestResult:
    """
    Represents the result of ingesting a document.

    After processing a file, we return this to tell the caller
    how many chunks were created and whether it succeeded.
    """

    source_file: str
    # The file that was ingested

    num_chunks: int
    # How many chunks were created from this file

    success: bool
    # Whether the ingestion completed without errors

    error_message: Optional[str] = None
    # If success is False, this explains what went wrong