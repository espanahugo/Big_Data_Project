"""Shared defaults and authentication for connections to Ollama."""

import os

GEMMA_MODEL = "gemma4:e4b-it-q4_K_M"
EMBEDDING_MODEL = "all-minilm"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"


def ollama_headers() -> dict[str, str]:
    """Use the Bearer token that the Ollama Python client reads from the environment."""
    api_key = os.getenv("OLLAMA_API_KEY")
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}
