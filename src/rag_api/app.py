"""FastAPI application factory — assembles the app from its parts."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .dependencies import get_cached_settings, get_chroma_collection, get_openai_client
from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate that the vector store exists on startup."""
    settings = get_cached_settings()
    if not settings.chroma_dir.exists():
        raise RuntimeError(
            f"ChromaDB directory not found: {settings.chroma_dir}\n"
            "Run the doc-qa-rag ingestion pipeline first: "
            "cd ../doc-qa-rag && uv run ingest"
        )
    yield


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="FEHB Plan Q&A API",
        description="RAG-powered question answering for Federal Employee Health Benefits plans.",
        version="0.1.0",
    )

    app.include_router(router)

    return app
