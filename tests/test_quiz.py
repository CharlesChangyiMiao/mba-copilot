"""Quiz generation stays within selected documents and cites real passages."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import HTTPException

from serverless.backend import index as backend


def _passage(document_id: str, number: int) -> dict[str, object]:
    """A passage shaped like a Pinecone search result."""
    return {
        "id": f"{document_id}_chunk_{number}",
        "document_id": document_id,
        "filename": f"{document_id}.pdf",
        "text": f"{document_id} explains concept {number}.",
        "score": 0.9,
    }


def _draft(source_index: int = 1, count: int = 3) -> str:
    """A model response with a selectable citation index."""
    return json.dumps(
        {
            "questions": [
                {
                    "question": f"What is concept {i}?",
                    "options": [f"Answer {i}", "Other A", "Other B", "Other C"],
                    "correct_index": 0,
                    "source_index": source_index,
                }
                for i in range(count)
            ]
        }
    )


def test_quiz_uses_only_selected_documents_and_binds_real_citations() -> None:
    """An unexpected unselected search hit cannot reach the model or the response."""
    candidates = [_passage("selected", 1), _passage("other", 1), _passage("selected", 2)]
    create = mock.MagicMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=_draft()))]
        )
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with (
        mock.patch.object(backend, "generate_embedding", return_value=[0.0]),
        mock.patch.object(backend, "query_similar", return_value=candidates) as query,
        mock.patch.object(backend, "get_openai", return_value=client),
    ):
        result = asyncio.run(backend.quiz(backend.QuizRequest(document_ids=["selected"])))

    assert query.call_args.kwargs["document_ids"] == ["selected"]
    assert len(result.questions) == 3
    assert all(question.source["document_id"] == "selected" for question in result.questions)
    model_messages = create.call_args.kwargs["messages"]
    assert "other explains" not in model_messages[-1]["content"]
    assert "selected explains" in model_messages[-1]["content"]


def test_quiz_requires_a_selection_and_readable_passages() -> None:
    """Empty selections and textless documents cannot produce a fabricated quiz."""
    with pytest.raises(HTTPException, match="Select at least one document"):
        asyncio.run(backend.quiz(backend.QuizRequest(document_ids=[])))
    with (
        mock.patch.object(backend, "generate_embedding", return_value=[0.0]),
        mock.patch.object(backend, "query_similar", return_value=[]),
        pytest.raises(HTTPException, match="No readable passages"),
    ):
        asyncio.run(backend.quiz(backend.QuizRequest(document_ids=["selected"])))


@pytest.mark.parametrize("raw", [_draft(source_index=3), _draft(count=2)])
def test_invalid_quiz_cannot_show_unsupported_answers(raw: str) -> None:
    """Every answer must have one of the supplied citations, and there must be three."""
    with pytest.raises(HTTPException) as exc_info:
        backend.parse_quiz(raw, [_passage("selected", 1)])
    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == "Couldn't create a valid quiz. Try again."


def test_quiz_internal_error_has_no_traceback_or_secret() -> None:
    """A backend failure remains server-side."""
    with (
        mock.patch.object(
            backend, "generate_embedding", side_effect=RuntimeError("secret-internal-error")
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        asyncio.run(backend.quiz(backend.QuizRequest(document_ids=["selected"])))
    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Failed to generate a quiz."
