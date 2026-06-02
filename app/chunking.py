"""
chunking.py — Text splitting into overlapping chunks.

Long documents need to be split into smaller pieces before
we can create embeddings and search them. This file does that.

Key concepts:
  - chunk_size:    how many characters per chunk (e.g. 500)
  - chunk_overlap: how many characters to repeat between chunks (e.g. 100)

Why overlap? So that sentences at the boundary between two chunks
are not cut in half. The overlap ensures context is preserved.

Pipeline position: SECOND
  raw text → [chunking.py] → list of DocumentChunk objects
"""

from typing import List
from app.models import DocumentChunk
from app.utils import make_chunk_id


def split_text_into_chunks(
    text: str,
    source_file: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[DocumentChunk]:
    """
    Split a long text string into overlapping chunks.

    Works by sliding a window of `chunk_size` characters across
    the text, stepping forward by `chunk_size - chunk_overlap`
    each time. This creates chunks that share some text at
    their boundaries.

    Args:
        text:          The full text to split.
        source_file:   The filename this text came from (for metadata).
        chunk_size:    Max characters per chunk. Default: 500.
        chunk_overlap: Characters to repeat between chunks. Default: 100.

    Returns:
        List of DocumentChunk objects.

    Raises:
        ValueError: If text is empty or chunk settings are invalid.

    Example:
        chunks = split_text_into_chunks(
            text="FastAPI is a modern...",
            source_file="guide.pdf"
        )
    """

    # Validate inputs
    if not text or not text.strip():
        raise ValueError("Cannot chunk empty text.")

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap cannot be negative, got {chunk_overlap}")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than "
            f"chunk_size ({chunk_size})"
        )

    text = text.strip()
    chunks: List[DocumentChunk] = []

    # How far to move forward each step
    step = chunk_size - chunk_overlap

    # Start position for the current chunk
    start = 0
    chunk_index = 0

    while start < len(text):
        # End position for this chunk
        end = start + chunk_size

        # Extract the chunk text
        chunk_text = text[start:end].strip()

        # Skip chunks that are just whitespace
        if chunk_text:
            chunk_id = make_chunk_id(source_file, chunk_index)

            chunk = DocumentChunk(
                chunk_id=chunk_id,
                source_file=source_file,
                chunk_index=chunk_index,
                text=chunk_text,
                char_start=start,
                char_end=min(end, len(text)),
            )
            chunks.append(chunk)
            chunk_index += 1

        # Move the window forward
        start += step

    if not chunks:
        raise ValueError(
            f"Text from '{source_file}' produced no chunks. "
            f"The text may be too short or consist only of whitespace."
        )

    return chunks


def chunk_document(
    text: str,
    source_file: str,
) -> List[DocumentChunk]:
    """
    Main entry point for chunking a document.

    Uses sensible defaults for chunk_size and chunk_overlap.
    These values work well for technical documentation.

    Why 500 characters?
      - Large enough to contain a meaningful idea
      - Small enough for precise retrieval
      - Fits comfortably within embedding model limits

    Why 100 character overlap?
      - 20% overlap preserves context at boundaries
      - Not so large that chunks are mostly duplicates

    Args:
        text:        Full extracted text of the document.
        source_file: Filename, used for chunk metadata.

    Returns:
        List of DocumentChunk objects ready for embedding.
    """

    chunks = split_text_into_chunks(
        text=text,
        source_file=source_file,
        chunk_size=500,
        chunk_overlap=100,
    )

    print(f"  ✓ Chunked '{source_file}' into {len(chunks)} chunks")
    return chunks