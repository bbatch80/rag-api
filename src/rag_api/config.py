"""Application settings — loads configuration from environment variables."""

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Server configuration loaded from environment variables.

    Pydantic Settings automatically reads environment variables matching
    each field name (case-insensitive). Defaults are used when a variable
    is not set.
    """

    openai_api_key: str
    chroma_dir: Path = Path.home() / "Work" / "agentic_engineering" / "Projects" / "doc-qa-rag" / "chroma_db"

    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    max_tokens: int = 1024
    temperature: float = 0.2
    collection_name: str = "fehb_plans"
    n_results: int = 5

    system_prompt: str = (
        "You are a helpful assistant that answers questions about Federal Employee "
        "Health Benefits (FEHB) plans. Use ONLY the provided context to answer. "
        "If the context doesn't contain the answer, say so clearly. "
        "Always cite which plan and page number your answer comes from."
    )


def get_settings() -> Settings:
    """Create a Settings instance, reading from environment variables."""
    return Settings()
