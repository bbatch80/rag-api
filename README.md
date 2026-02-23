# RAG API Service

REST API for the Federal Healthcare Plan Q&A system. Wraps the RAG pipeline from [doc-qa-rag](https://github.com/bbatch80/doc-qa-rag) in a FastAPI service with proper request validation, error handling, and structured responses.

![Swagger UI showing API endpoints](docs/swagger-overview.png)

## What This Demonstrates

- **FastAPI**: Modern Python web framework built for AI/ML services
- **REST API design**: Proper endpoints, request/response models, status codes
- **Pydantic validation**: Automatic input validation and serialization
- **Production patterns**: Health checks, error handling, dependency injection
- **RAG as a service**: Taking an AI system from CLI to API

## Why an API?

In production, AI systems are consumed through APIs, not CLI tools. A mobile app, web frontend, or internal tool calls your API endpoint. This project shows you can take an AI pipeline and ship it as a service.

## Example

    POST /ask
    {"question": "What is the specialist copay for GEHA?"}

![API response with answer and source citations](docs/ask-response.png)

The API returns a structured JSON response with the answer, source citations (plan name and page number), and the original question.

## Setup

    git clone <repo-url>
    cd rag-api
    uv sync
    export OPENAI_API_KEY='your-key-here'

You need the ChromaDB vector store from doc-qa-rag already built. Set the path:

    export CHROMA_DIR='/path/to/doc-qa-rag/chroma_db'

Start the server:

    uv run start

The API is available at http://localhost:8000. Interactive docs at http://localhost:8000/docs.

## Endpoints

    GET  /health          - Health check
    POST /ask             - Ask a question about FEHB plans

## Testing

    uv run pytest -v

All tests use mocked dependencies — no API keys or vector store needed.

## Project Structure

    src/rag_api/
        config.py       - Settings and environment configuration
        models.py       - Pydantic request/response models
        dependencies.py - FastAPI dependency injection
        routes.py       - API endpoint handlers
        app.py          - FastAPI application factory
        server.py       - Uvicorn server entry point
    tests/              - API tests with mocked RAG engine
