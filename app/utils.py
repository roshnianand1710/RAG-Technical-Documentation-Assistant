"""
utils.py — Shared helper functions.

Small utility functions used across the app.
Nothing here is specific to one feature — these are
general-purpose tools for text cleaning, formatting, etc.
"""

import re
import os
from typing import List
from app.models import RetrievedChunk


def clean_text(text: str) -> str:
    """
    Clean raw extracted text before chunking or embedding.

    Removes extra whitespace, weird control characters, and
    normalises line breaks. This prevents junk from getting
    into our vector store.

    Args:
        text: Raw text extracted from a PDF, TXT, or MD file.

    Returns:
        Cleaned text string.

    Example:
        >>> clean_text("Hello   \n\n\n   world  ")
        "Hello world"
    """

    if not text or not text.strip():
        return ""

    # Replace all newlines and tabs with a single space
    text = re.sub(r'[\n\r\t]+', ' ', text)

    # Collapse multiple spaces into one
    text = re.sub(r' {2,}', ' ', text)

    # Remove non-printable control characters (except normal space)
    text = re.sub(r'[^\x20-\x7E\u00A0-\uFFFF]', '', text)

    return text.strip()


def format_citation(chunk: RetrievedChunk, index: int) -> str:
    """
    Format a single retrieved chunk as a readable citation string.

    This is the citation that appears at the end of an answer, like:
        [Source 1] fastapi_docs.pdf — Chunk 3 — "FastAPI is a modern..."

    Args:
        chunk: A RetrievedChunk from the retrieval step.
        index: The citation number (1, 2, 3...) shown to the user.

    Returns:
        A formatted citation string.
    """

    # Show only the filename, not the full path
    filename = os.path.basename(chunk.chunk.source_file)

    # Take first 120 characters of text as a preview
    excerpt = chunk.chunk.text[:120].strip()
    if len(chunk.chunk.text) > 120:
        excerpt += "..."

    return (
        f"[Source {index}] {filename} "
        f"— Chunk {chunk.chunk.chunk_index} "
        f"— \"{excerpt}\""
    )


def format_context_block(retrieved_chunks: List[RetrievedChunk]) -> str:
    """
    Build the context block we inject into the LLM prompt.

    This takes the retrieved chunks and formats them as a
    numbered list that we paste into the prompt so the LLM
    can read the documentation before answering.

    Args:
        retrieved_chunks: List of chunks returned by retrieval.

    Returns:
        A formatted multi-line string ready to inject into a prompt.

    Example output:
        [Document 1] source: fastapi_docs.pdf
        FastAPI is a modern, fast web framework for building APIs...

        [Document 2] source: intro.txt
        You can install FastAPI with: pip install fastapi...
    """

    if not retrieved_chunks:
        return "No relevant documentation found."

    blocks = []
    for i, rc in enumerate(retrieved_chunks, start=1):
        filename = os.path.basename(rc.chunk.source_file)
        block = (
            f"[Document {i}] source: {filename}\n"
            f"{rc.chunk.text.strip()}"
        )
        blocks.append(block)

    return "\n\n".join(blocks)


def is_supported_file(filename: str) -> bool:
    """
    Check whether a file type is supported for ingestion.

    We only accept PDF, TXT, and Markdown files.

    Args:
        filename: The name of the uploaded file.

    Returns:
        True if supported, False otherwise.
    """

    supported_extensions = {".pdf", ".txt", ".md"}
    _, ext = os.path.splitext(filename.lower())
    return ext in supported_extensions


def make_chunk_id(source_file: str, chunk_index: int) -> str:
    """
    Create a unique ID for a chunk.

    Used to identify each chunk in storage.

    Args:
        source_file: The filename the chunk came from.
        chunk_index: The chunk's position within the file.

    Returns:
        A string like "fastapi_docs.pdf_chunk_3"

    Example:
        >>> make_chunk_id("fastapi_docs.pdf", 3)
        "fastapi_docs.pdf_chunk_3"
    """

    basename = os.path.basename(source_file)
    return f"{basename}_chunk_{chunk_index}"