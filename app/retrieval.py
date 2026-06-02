"""
retrieval.py — Vector index building and semantic search.

Loads chunk embeddings and finds the most similar chunks to a
question using cosine similarity (numpy dot product on
unit-normalised vectors).

Pipeline position: FOURTH
  user question → embed → [retrieval.py] → top N relevant chunks
"""

import os
import numpy as np
from typing import List, Optional, Tuple
from app.models import DocumentChunk, RetrievedChunk
from app.embeddings import load_embeddings, embed_query
from app.config import settings


# ---------------------------------------------------------------------------
# In-memory cache — avoid reloading 10k+ vectors on every /ask
# ---------------------------------------------------------------------------

_index_cache: dict = {
    "index": None,
    "chunks": None,
    "mtime": None,
}


def invalidate_index_cache() -> None:
    """Clear cached index (call after ingest updates the pickle file)."""
    _index_cache["index"] = None
    _index_cache["chunks"] = None
    _index_cache["mtime"] = None


def warm_index_cache() -> None:
    """Load index at startup so the first question is fast."""
    embeddings_path = os.path.join(
        settings.processed_data_dir,
        "chunks_and_embeddings.pkl",
    )
    if os.path.exists(embeddings_path):
        load_index_and_chunks()


# ---------------------------------------------------------------------------
# Numpy vector index (cosine similarity via normalised dot product)
# ---------------------------------------------------------------------------

class VectorIndex:
    """
    In-memory index for cosine similarity search.

    Uses numpy instead of FAISS for compatibility on macOS/Python 3.13
    where faiss-cpu can segfault on index.add().
    """

    def __init__(self, embeddings: np.ndarray):
        if embeddings is None or len(embeddings) == 0:
            raise ValueError(
                "Cannot build an index from empty embeddings. "
                "Have you ingested any documents yet?"
            )

        matrix = embeddings.astype(np.float32, copy=True)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._vectors = matrix / norms
        self.ntotal = len(self._vectors)
        self._dim = self._vectors.shape[1]

    def search(self, query_vector: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (scores, indices) with shapes (1, top_k), matching FAISS-style API.
        """
        q = query_vector.astype(np.float32).reshape(-1)
        norm = np.linalg.norm(q)
        if norm > 0:
            q = q / norm

        scores_all = self._vectors @ q
        k = min(top_k, self.ntotal)

        if k >= self.ntotal:
            indices = np.argsort(-scores_all)
        else:
            # Largest scores live in the last k slots of argpartition(..., -k)
            indices = np.argpartition(scores_all, -k)[-k:]
            indices = indices[np.argsort(scores_all[indices])[::-1]]

        scores = scores_all[indices].astype(np.float32)
        return scores.reshape(1, -1), indices.reshape(1, -1).astype(np.int64)


def build_vector_index(embeddings: np.ndarray) -> VectorIndex:
    """Build a searchable index from an embedding matrix."""
    index = VectorIndex(embeddings)
    print(
        f"  ✓ Built search index with {index.ntotal} vectors "
        f"({index._dim} dimensions each)"
    )
    return index


def load_index_and_chunks() -> Tuple[VectorIndex, List[DocumentChunk]]:
    """
    Load saved chunks + embeddings from disk and build a search index.

    Results are cached in memory until the pickle file changes.

    Returns:
        Tuple of (vector_index, chunks_list)

    Raises:
        FileNotFoundError: If no documents have been ingested yet.
    """

    embeddings_path = os.path.join(
        settings.processed_data_dir,
        "chunks_and_embeddings.pkl",
    )

    mtime = os.path.getmtime(embeddings_path)
    if (
        _index_cache["index"] is not None
        and _index_cache["mtime"] == mtime
    ):
        return _index_cache["index"], _index_cache["chunks"]

    chunks, embeddings = load_embeddings(embeddings_path)
    index = build_vector_index(embeddings)

    _index_cache["index"] = index
    _index_cache["chunks"] = chunks
    _index_cache["mtime"] = mtime

    return index, chunks


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def _filter_chunk_indices(
    chunks: List[DocumentChunk],
    source_files: Optional[List[str]] = None,
) -> Optional[np.ndarray]:
    """Row indices to search when limiting to specific ingested files."""
    if not source_files:
        return None

    allowed = {os.path.basename(f) for f in source_files}
    indices = [
        i for i, chunk in enumerate(chunks)
        if os.path.basename(chunk.source_file) in allowed
    ]
    return np.array(indices, dtype=np.int64) if indices else np.array([], dtype=np.int64)


def search(
    query: str,
    top_k: int = None,
    source_files: Optional[List[str]] = None,
) -> List[RetrievedChunk]:
    """
    Search for the most relevant chunks for a given query.

    Args:
        query: The user's question as a plain string.
        top_k: How many chunks to return. Defaults to settings value.

    Returns:
        List of RetrievedChunk objects, sorted by relevance (best first).
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k is None:
        top_k = settings.top_k_results

    index, chunks = load_index_and_chunks()
    subset = _filter_chunk_indices(chunks, source_files)

    if subset is not None and len(subset) == 0:
        print("  ⚠ No chunks found for the selected document(s).")
        return []

    top_k = min(top_k, len(subset) if subset is not None else len(chunks))

    query_vector = embed_query(query)

    if subset is not None:
        subset_vectors = index._vectors[subset]
        q = query_vector.astype(np.float32).reshape(-1)
        norm = np.linalg.norm(q)
        if norm > 0:
            q = q / norm
        scores_all = subset_vectors @ q
        k = min(top_k, len(subset))
        if k >= len(subset):
            local_order = np.argsort(-scores_all)
        else:
            local_order = np.argpartition(scores_all, -k)[-k:]
            local_order = local_order[np.argsort(scores_all[local_order])[::-1]]
        scores = scores_all[local_order].astype(np.float32)
        indices = subset[local_order]
    else:
        scores, indices = index.search(query_vector, top_k)
        indices = indices[0]
        scores = scores[0]

    results: List[RetrievedChunk] = []

    for score, idx in zip(scores, indices):
        if idx < 0:
            continue

        results.append(
            RetrievedChunk(chunk=chunks[int(idx)], score=float(score))
        )

    results.sort(key=lambda x: x.score, reverse=True)

    print(f"  ✓ Retrieved {len(results)} chunks for query: '{query[:60]}...'")
    return results


def search_with_threshold(
    query: str,
    top_k: int = None,
    min_score: float = 0.2,
    source_files: Optional[List[str]] = None,
) -> List[RetrievedChunk]:
    """
    Search for relevant chunks but filter out weak matches.

    Uses a relative threshold too: keep results within 0.15 of the best
    score so good matches are not dropped when absolute scores are modest.
    """

    results = search(query, top_k=top_k, source_files=source_files)
    if not results:
        return []

    best = results[0].score
    relative_floor = best - 0.15
    effective_min = min(min_score, relative_floor)

    filtered = [r for r in results if r.score >= effective_min]

    if not filtered and best > 0:
        filtered = [results[0]]

    if not filtered:
        print(
            f"  ⚠ No chunks passed the relevance threshold ({min_score}). "
            f"The question may not match any ingested documents."
        )

    return filtered
