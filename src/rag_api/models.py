"""Request and response models — defines the API's data contracts."""

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    """Incoming question from an API consumer."""

    question: str = Field(min_length=1, max_length=1000, description="Question about FEHB healthcare plans")
    n_results: int = Field(default=5, ge=1, le=20, description="Number of document chunks to retrieve")


class Source(BaseModel):
    """A cited source from the retrieved documents."""

    plan: str
    page: int


class AnswerResponse(BaseModel):
    """Structured answer returned to the API consumer."""

    answer: str
    sources: list[Source]
    question: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
