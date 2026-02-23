"""FastAPI dependencies — shared resources injected into route handlers."""

from functools import lru_cache

from openai import OpenAI

import chromadb

from .config import Settings, get_settings


@lru_cache
def get_cached_settings() -> Settings:
    """Return a cached Settings instance so environment is only read once."""
    return get_settings()


@lru_cache
def get_openai_client() -> OpenAI:
    """Create a cached OpenAI client using the configured API key."""
    return OpenAI(api_key=get_cached_settings().openai_api_key)


@lru_cache
def get_chroma_collection() -> chromadb.Collection:
    """Open the cached ChromaDB collection containing embedded FEHB documents."""
    settings = get_cached_settings()
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )
