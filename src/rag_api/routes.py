"""API route handlers — the endpoints consumers call."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from openai import OpenAI

import chromadb

from .config import Settings
from .dependencies import get_cached_settings, get_chroma_collection, get_openai_client
from .models import AnswerResponse, HealthResponse, QuestionRequest, Source

router = APIRouter()


def _build_context(documents: list[str], metadatas: list[dict]) -> str:
    """Format retrieved chunks into a labeled context string for the LLM."""
    parts = []
    for doc, meta in zip(documents, metadatas):
        source = meta["source"].replace(".pdf", "")
        parts.append(f"[{source}, page {meta['page']}]\n{doc}")
    return "\n\n---\n\n".join(parts)


def _deduplicate_sources(metadatas: list[dict]) -> list[Source]:
    """Build a list of unique source citations from chunk metadata."""
    seen = set()
    sources = []
    for meta in metadatas:
        key = (meta["source"], meta["page"])
        if key not in seen:
            seen.add(key)
            sources.append(Source(plan=meta["source"], page=meta["page"]))
    return sources


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Returns service status. Used by load balancers and monitoring."""
    return HealthResponse(status="healthy", version="0.1.0")


@router.post("/ask", response_model=AnswerResponse)
async def ask_question(
    request: QuestionRequest,
    settings: Annotated[Settings, Depends(get_cached_settings)],
    openai_client: Annotated[OpenAI, Depends(get_openai_client)],
    collection: Annotated[chromadb.Collection, Depends(get_chroma_collection)],
):
    """Answer a question about FEHB healthcare plans using RAG.

    Embeds the question, searches the vector store for relevant chunks,
    and sends the context to the LLM for a grounded answer.
    """
    # Step 1: Embed the question
    embed_response = openai_client.embeddings.create(
        model=settings.embedding_model,
        input=[request.question],
    )
    query_embedding = embed_response.data[0].embedding

    # Step 2: Search for relevant chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=request.n_results,
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    if not documents:
        raise HTTPException(
            status_code=404,
            detail="No relevant documents found for this question.",
        )

    # Step 3: Build context and ask the LLM
    context = _build_context(documents, metadatas)
    user_message = (
        f"Context from healthcare plan documents:\n\n"
        f"{context}\n\n"
        f"---\n\n"
        f"Question: {request.question}"
    )

    completion = openai_client.chat.completions.create(
        model=settings.chat_model,
        max_tokens=settings.max_tokens,
        temperature=settings.temperature,
        messages=[
            {"role": "system", "content": settings.system_prompt},
            {"role": "user", "content": user_message},
        ],
    )

    return AnswerResponse(
        answer=completion.choices[0].message.content,
        sources=_deduplicate_sources(metadatas),
        question=request.question,
    )
