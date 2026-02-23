"""Tests for Pydantic request/response models."""

import pytest
from pydantic import ValidationError

from rag_api.models import AnswerResponse, QuestionRequest, Source


class TestQuestionRequest:
    def test_valid_question(self):
        req = QuestionRequest(question="What is the copay?")
        assert req.question == "What is the copay?"
        assert req.n_results == 5

    def test_custom_n_results(self):
        req = QuestionRequest(question="Coverage?", n_results=10)
        assert req.n_results == 10

    def test_empty_question_rejected(self):
        with pytest.raises(ValidationError):
            QuestionRequest(question="")

    def test_question_too_long_rejected(self):
        with pytest.raises(ValidationError):
            QuestionRequest(question="x" * 1001)

    def test_n_results_below_minimum_rejected(self):
        with pytest.raises(ValidationError):
            QuestionRequest(question="Valid?", n_results=0)

    def test_n_results_above_maximum_rejected(self):
        with pytest.raises(ValidationError):
            QuestionRequest(question="Valid?", n_results=21)


class TestAnswerResponse:
    def test_valid_response(self):
        resp = AnswerResponse(
            answer="The copay is $30.",
            sources=[Source(plan="geha.pdf", page=42)],
            question="What is the copay?",
        )
        assert resp.answer == "The copay is $30."
        assert len(resp.sources) == 1
        assert resp.sources[0].plan == "geha.pdf"
