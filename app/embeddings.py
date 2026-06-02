"""
embeddings.py — Convert text chunks into vector embeddings.

An embedding is a list of numbers (a vector) that captures
the meaning of a piece of text. Similar texts produce similar
vectors. This is what makes semantic search possible.

We use sentence-transformers which runs entirely locally —
no API key, no cost, no internet needed after first download.

Pipeline position: THIRD
  DocumentChunk list → [embeddings.py] → chunks + their vectors
"""

import os
import pickle
import numpy as np
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
from app.models import DocumentChunk
from app.config import settings


# ---------------------------------------------------------------------------
# Model loader — load once, reuse everywhere
# ---------------------------------------------------------------------------

# We use a module-level variable so the model is only loaded once.
# Loading a model takes ~1 second; we don't want that on every request.
_embedding_model: SentenceTransformer = None


def get_embedding_model() -> SentenceTransformer:
    """
    Load and return the sentence-transformers model.

    Uses a module-level cache so the model is only loaded once
    per application run. Subsequent calls return instantly.

    Returns:
        A loaded SentenceTransformer model.
    """

    global _embedding_model

    if _embedding_model is None:
        print(f"  Loading embedding model: {settings.embedding_model}")
        _embedding_model = SentenceTransformer(settings.embedding_model)
        print(f"  ✓ Embedding model loaded")

    return _embedding_model


# ---------------------------------------------------------------------------
# Embedding functions
# ---------------------------------------------------------------------------

def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Convert a list of text strings into a 2D array of embeddings.

    Each row in the output corresponds to one input text.
    Each column is one dimension of the embedding vector.

    For all-MiniLM-L6-v2, each vector has 384 dimensions.

    Args:
        texts: List of text strings to embed.

    Returns:
        numpy array of shape (len(texts), 384)

    Example:
        vectors = embed_texts(["FastAPI is fast", "Python is great"])
        # vectors.shape == (2, 384)
    """

    if not texts:
        raise ValueError("Cannot embed an empty list of texts.")

    model = get_embedding_model()

    # encode() returns a numpy array automatically
    # show_progress_bar=True prints a progress bar for large batches
    embeddings = model.encode(
        texts,
        show_progress_bar=len(texts) > 10,
        convert_to_numpy=True,
    )

    return embeddings


def embed_chunks(chunks: List[DocumentChunk]) -> Tuple[List[DocumentChunk], np.ndarray]:
    """
    Embed a list of DocumentChunk objects.

    Extracts the text from each chunk, embeds them all in one
    batch (faster than one at a time), and returns both the
    chunks and their corresponding embedding matrix.

    Args:
        chunks: List of DocumentChunk objects to embed.

    Returns:
        Tuple of:
          - The original chunks list (unchanged)
          - numpy array of embeddings, shape (len(chunks), 384)

    Example:
        chunks, vectors = embed_chunks(my_chunks)
        # vectors[0] is the embedding for chunks[0]
        # vectors[1] is the embedding for chunks[1]
        # ...and so on
    """

    if not chunks:
        raise ValueError("Cannot embed an empty list of chunks.")

    texts = [chunk.text for chunk in chunks]
    print(f"  Embedding {len(texts)} chunks...")

    embeddings = embed_texts(texts)

    print(f"  ✓ Created {len(embeddings)} embeddings "
          f"(each with {embeddings.shape[1]} dimensions)")

    return chunks, embeddings


def embed_query(query: str) -> np.ndarray:
    """
    Embed a single query string for search.

    Used at question time: we embed the user's question so we
    can compare it against stored chunk embeddings.

    Args:
        query: The user's question as a string.

    Returns:
        1D numpy array of shape (384,)

    Example:
        vector = embed_query("What is FastAPI?")
        # vector.shape == (384,)
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    model = get_embedding_model()

    # encode() a single string returns a 1D array
    embedding = model.encode(query, convert_to_numpy=True)

    return embedding


# ---------------------------------------------------------------------------
# Persistence — save and load embeddings to/from disk
# ---------------------------------------------------------------------------

def save_embeddings(
    chunks: List[DocumentChunk],
    embeddings: np.ndarray,
    output_dir: str,
) -> str:
    """
    Save chunks and their embeddings to disk.

    We use Python's pickle format to save both the chunk
    objects and the numpy embedding array together.

    Args:
        chunks:     List of DocumentChunk objects.
        embeddings: Numpy array of embeddings (one per chunk).
        output_dir: Directory to save the file in.

    Returns:
        Path to the saved file.
    """

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "chunks_and_embeddings.pkl")

    # Load existing data if present; replace chunks from re-uploaded files
    existing_chunks: List[DocumentChunk] = []
    existing_embeddings = None

    if os.path.exists(output_path):
        existing_chunks, existing_embeddings = load_embeddings(output_path)
        replaced_files = {c.source_file for c in chunks}
        if replaced_files:
            kept_indices = [
                i for i, c in enumerate(existing_chunks)
                if c.source_file not in replaced_files
            ]
            if len(kept_indices) < len(existing_chunks):
                print(
                    f"  Replacing chunks from {len(replaced_files)} re-uploaded file(s)..."
                )
                existing_chunks = [existing_chunks[i] for i in kept_indices]
                existing_embeddings = existing_embeddings[kept_indices]
            else:
                print(f"  Found {len(existing_chunks)} existing chunks, appending...")

    all_chunks = existing_chunks + chunks

    if existing_embeddings is not None and len(existing_embeddings) > 0:
        all_embeddings = np.vstack([existing_embeddings, embeddings])
    else:
        all_embeddings = embeddings

    # Atomic write so /ask never reads a half-written pickle
    tmp_path = output_path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump({"chunks": all_chunks, "embeddings": all_embeddings}, f)
    os.replace(tmp_path, output_path)

    print(f"  ✓ Saved {len(all_chunks)} total chunks to {output_path}")
    return output_path


def load_embeddings(
    file_path: str,
) -> Tuple[List[DocumentChunk], np.ndarray]:
    """
    Load chunks and embeddings from a saved pickle file.

    Args:
        file_path: Path to the .pkl file saved by save_embeddings().

    Returns:
        Tuple of (chunks list, embeddings numpy array)

    Raises:
        FileNotFoundError: If the file doesn't exist.
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"No embeddings file found at '{file_path}'. "
            f"Have you ingested any documents yet? "
            f"Try POST /ingest first."
        )

    with open(file_path, "rb") as f:
        data = pickle.load(f)

    chunks = data["chunks"]
    embeddings = data["embeddings"]

    print(f"  ✓ Loaded {len(chunks)} chunks from {file_path}")
    return chunks, embeddings