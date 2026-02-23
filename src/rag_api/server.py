"""Server entry point — starts the API with Uvicorn."""

import uvicorn

from .app import create_app

app = create_app()


def main():
    """Launch the development server."""
    uvicorn.run(
        "rag_api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
