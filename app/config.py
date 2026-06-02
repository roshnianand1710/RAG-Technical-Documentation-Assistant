"""
config.py — Application settings loader.

Reads environment variables from .env and exposes them
as a single settings object used across the entire app.

Stack:
- Chat:       OpenRouter (free models via OpenAI-compatible API)
- Embeddings: sentence-transformers (runs locally, no API key needed)
"""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """
    All configuration values for the application.
    Pydantic reads these automatically from environment variables.
    If a required variable is missing, the app raises a clear error on startup.
    """

    # --- OpenRouter (for chat / answering questions) ---
    openrouter_api_key: str
    # Required. Get yours free at https://openrouter.ai/keys

    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # The URL that replaces OpenAI's endpoint when using OpenRouter.

    openrouter_chat_model: str = "openai/gpt-oss-20b:free"
    # The free LLM used to answer questions.

    # --- Embeddings (local, no API key needed) ---
    embedding_model: str = "all-MiniLM-L6-v2"
    # Runs entirely on your laptop via sentence-transformers.
    # Produces 384-dimensional vectors.

    # --- Retrieval ---
    top_k_results: int = 5
    # How many chunks to retrieve when answering a question.

    # --- Storage ---
    processed_data_dir: str = "data/processed"
    # Where chunks + FAISS index are saved on disk.

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """
    Returns the settings object.
    Only reads .env once, then caches the result.
    """
    return Settings()


# Single shared instance — import this everywhere
settings = get_settings()