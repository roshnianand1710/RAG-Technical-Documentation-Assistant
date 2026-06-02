"""
ingest.py — Document loading and text extraction.

Reads PDF, TXT, and Markdown files from disk and returns
their raw text content. Each file type needs a different
extraction approach.

Pipeline position: FIRST
  File on disk → [ingest.py] → raw text string
"""

import os
from pathlib import Path
from pypdf import PdfReader
from app.utils import clean_text, is_supported_file


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extract all text from a PDF file.

    Reads every page and joins the text together.
    Skips pages that have no extractable text (e.g. scanned images).

    Args:
        file_path: Full path to the PDF file.

    Returns:
        A single string containing all extracted text.

    Raises:
        ValueError: If the PDF has no extractable text at all.
    """

    reader = PdfReader(file_path)
    pages_text = []

    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            # Clean each page before adding it
            cleaned = clean_text(page_text)
            if cleaned:
                pages_text.append(cleaned)

    if not pages_text:
        raise ValueError(
            f"No extractable text found in '{file_path}'. "
            f"The PDF may contain only scanned images. "
            f"Try a text-based PDF instead."
        )

    # Join all pages with a space between them
    return " ".join(pages_text)


def extract_text_from_txt(file_path: str) -> str:
    """
    Extract text from a plain .txt file.

    Args:
        file_path: Full path to the TXT file.

    Returns:
        The file contents as a string.

    Raises:
        ValueError: If the file is empty.
    """

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    cleaned = clean_text(text)

    if not cleaned:
        raise ValueError(f"The file '{file_path}' appears to be empty.")

    return cleaned


def extract_text_from_markdown(file_path: str) -> str:
    """
    Extract text from a Markdown (.md) file.

    Markdown is plain text with formatting symbols like # and *.
    We read it as-is — the LLM handles markdown formatting fine.

    Args:
        file_path: Full path to the Markdown file.

    Returns:
        The file contents as a string.

    Raises:
        ValueError: If the file is empty.
    """

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    cleaned = clean_text(text)

    if not cleaned:
        raise ValueError(f"The file '{file_path}' appears to be empty.")

    return cleaned


def load_document(file_path: str) -> str:
    """
    Load a document from disk and extract its text.

    This is the main entry point for ingestion. It figures out
    the file type and calls the right extraction function.

    Args:
        file_path: Full path to the file to load.

    Returns:
        Extracted text as a string.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file type is not supported or file is empty.

    Example:
        text = load_document("data/raw/my_guide.pdf")
    """

    # Check the file actually exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"File not found: '{file_path}'. "
            f"Make sure you placed it in the data/raw/ folder."
        )

    # Check the file type is supported
    filename = os.path.basename(file_path)
    if not is_supported_file(filename):
        _, ext = os.path.splitext(filename)
        raise ValueError(
            f"Unsupported file type: '{ext}'. "
            f"Supported types are: .pdf, .txt, .md"
        )

    # Check the file is not empty on disk
    if os.path.getsize(file_path) == 0:
        raise ValueError(f"The file '{file_path}' is empty (0 bytes).")

    # Route to the correct extractor based on file extension
    _, ext = os.path.splitext(filename.lower())

    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext == ".txt":
        return extract_text_from_txt(file_path)
    elif ext == ".md":
        return extract_text_from_markdown(file_path)
    else:
        # Should never reach here due to is_supported_file check above
        raise ValueError(f"Unhandled file type: '{ext}'")


def load_all_documents_from_directory(directory: str) -> dict[str, str]:
    """
    Load all supported documents from a directory.

    Scans a folder and extracts text from every supported file.
    Returns a dictionary mapping filename → extracted text.

    Args:
        directory: Path to the folder to scan.

    Returns:
        Dict of {filename: extracted_text} for each loaded file.

    Example:
        docs = load_all_documents_from_directory("data/raw")
        # {"guide.pdf": "FastAPI is...", "notes.txt": "..."}
    """

    if not os.path.exists(directory):
        raise FileNotFoundError(
            f"Directory not found: '{directory}'"
        )

    results = {}
    skipped = []

    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)

        # Skip subdirectories
        if not os.path.isfile(file_path):
            continue

        # Skip unsupported file types silently
        if not is_supported_file(filename):
            skipped.append(filename)
            continue

        try:
            text = load_document(file_path)
            results[filename] = text
            print(f"  ✓ Loaded: {filename} ({len(text):,} characters)")
        except Exception as e:
            print(f"  ✗ Skipped: {filename} — {e}")

    if skipped:
        print(f"  ℹ Ignored {len(skipped)} unsupported file(s): {skipped}")

    return results