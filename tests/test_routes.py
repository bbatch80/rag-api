"""Tests for API endpoints using mocked dependencies."""

from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_api.routes import router
from rag_api.dependencies import get_cached_settings, get_chroma_collection, get_openai_client

import chromadb
from openai import OpenAI

from rag_api.config import Settings


@pytest.fixture
def mock_settings():
    settings = MagicMock(spec=Settings)
    settings.embedding_model = "text-embedding-3-small"
    settings.chat_model = "gpt-4o-mini"
    settings.max_tokens = 1024
    settings.temperature = 0.2
    settings.system_prompt = "You are a test assistant."
    return settings


@pytest.fixture
def mock_openai():
    client = MagicMock(spec=OpenAI)

    # Mock the embedding response
    embed_item = MagicMock()
    embed_item.embedding = [0.1, 0.2, 0.3]
    client.embeddings.create.return_value.data = [embed_item]

    # Mock the chat completion response
    choice = MagicMock()
    choice.message.content = "The copay is $30 for specialists."
    client.chat.completions.create.return_value.choices = [choice]

    return client


@pytest.fixture
def mock_collection():
    collection = MagicMock(spec=chromadb.Collection)
    collection.query.return_value = {
        "documents": [["Copay is $30 for specialists."]],
        "metadatas": [[{"source": "geha-standard-2025.pdf", "page": 42, "chunk_index": 0}]],
        "distances": [[0.15]],
    }
    return collection


@pytest.fixture
def client(mock_settings, mock_openai, mock_collection):
    """Create a test client with all dependencies mocked."""
    app = FastAPI()
    app.include_router(router)

    app.dependency_overrides[get_cached_settings] = lambda: mock_settings
    app.dependency_overrides[get_openai_client] = lambda: mock_openai
    app.dependency_overrides[get_chroma_collection] = lambda: mock_collection

    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_body(self, client):
        data = client.get("/health").json()
        assert data["status"] == "healthy"
        assert data["version"] == "0.1.0"


class TestAskEndpoint:
    def test_returns_answer(self, client):
        response = client.post("/ask", json={"question": "What is the specialist copay?"})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "The copay is $30 for specialists."
        assert data["question"] == "What is the specialist copay?"

    def test_returns_sources(self, client):
        data = client.post("/ask", json={"question": "Copay?"}).json()
        assert len(data["sources"]) == 1
        assert data["sources"][0]["plan"] == "geha-standard-2025.pdf"
        assert data["sources"][0]["page"] == 42

    def test_deduplicates_sources(self, client, mock_collection):
        # Two chunks from the same page
        mock_collection.query.return_value = {
            "documents": [["chunk 1", "chunk 2"]],
            "metadatas": [[
                {"source": "plan.pdf", "page": 10, "chunk_index": 0},
                {"source": "plan.pdf", "page": 10, "chunk_index": 1},
            ]],
            "distances": [[0.1, 0.2]],
        }
        data = client.post("/ask", json={"question": "Test?"}).json()
        assert len(data["sources"]) == 1

    def test_custom_n_results(self, client, mock_collection):
        client.post("/ask", json={"question": "Test?", "n_results": 3})
        mock_collection.query.assert_called_once()
        call_kwargs = mock_collection.query.call_args[1]
        assert call_kwargs["n_results"] == 3

    def test_empty_question_returns_422(self, client):
        response = client.post("/ask", json={"question": ""})
        assert response.status_code == 422

    def test_missing_question_returns_422(self, client):
        response = client.post("/ask", json={})
        assert response.status_code == 422

    def test_no_results_returns_404(self, client, mock_collection):
        mock_collection.query.return_value = {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }
        response = client.post("/ask", json={"question": "Something obscure?"})
        assert response.status_code == 404
