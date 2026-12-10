import pytest

from app.services import rag_service


@pytest.fixture
def relevant_chunks():
    return [
        {
            "id": "collection-a:doc-001:1",
            "text": "RAG stands for Retrieval-Augmented Generation.",
            "metadata": {
                "collection_id": "collection-a",
                "document_id": "doc-001",
                "page_number": 1,
            },
            "distance": 0.05,
        },
        {
            "id": "collection-a:doc-001:2",
            "text": "RAG retrieves relevant information before generating an answer.",
            "metadata": {
                "collection_id": "collection-a",
                "document_id": "doc-001",
                "page_number": 2,
            },
            "distance": 0.10,
        },
    ]


def test_ask_question_generates_answer(monkeypatch, relevant_chunks):
    monkeypatch.setattr(
        rag_service,
        "generate_embedding",
        lambda question: [0.1, 0.2, 0.3],
    )

    monkeypatch.setattr(
        rag_service,
        "search_chunks",
        lambda **kwargs: relevant_chunks,
    )

    def fake_generate_response(prompt, system_prompt):
        assert "RAG stands for Retrieval-Augmented Generation." in prompt
        assert "What does RAG stand for?" in prompt
        assert system_prompt == rag_service.SYSTEM_PROMPT

        return "RAG stands for Retrieval-Augmented Generation."

    monkeypatch.setattr(
        rag_service,
        "generate_response",
        fake_generate_response,
    )

    result = rag_service.ask_question(
        question="What does RAG stand for?",
        collection_id="collection-a",
        document_id="doc-001",
    )

    assert result["answer"] == (
        "RAG stands for Retrieval-Augmented Generation."
    )
    assert result["retrieved_chunks"] == 2


def test_ask_question_returns_source_pages(monkeypatch, relevant_chunks):
    monkeypatch.setattr(
        rag_service,
        "generate_embedding",
        lambda question: [0.1, 0.2, 0.3],
    )

    monkeypatch.setattr(
        rag_service,
        "search_chunks",
        lambda **kwargs: relevant_chunks,
    )

    monkeypatch.setattr(
        rag_service,
        "generate_response",
        lambda **kwargs: "RAG answer.",
    )

    result = rag_service.ask_question(
        question="What is RAG?",
        collection_id="collection-a",
    )

    assert result["sources"] == [
        {"page_number": 1},
        {"page_number": 2},
    ]


def test_ask_question_abstains_without_relevant_chunks(monkeypatch):
    monkeypatch.setattr(
        rag_service,
        "generate_embedding",
        lambda question: [0.1, 0.2, 0.3],
    )

    monkeypatch.setattr(
        rag_service,
        "search_chunks",
        lambda **kwargs: [],
    )

    def unexpected_llm_call(**kwargs):
        pytest.fail("LLM should not be called without relevant chunks.")

    monkeypatch.setattr(
        rag_service,
        "generate_response",
        unexpected_llm_call,
    )

    result = rag_service.ask_question(
        question="Who created Python?",
        collection_id="collection-a",
    )

    assert result["answer"] == (
        "The provided document does not contain enough "
        "information to answer this question."
    )
    assert result["sources"] == []
    assert result["retrieved_chunks"] == 0


def test_ask_question_filters_irrelevant_chunks(monkeypatch):
    chunks = [
        {
            "id": "chunk-1",
            "text": "Relevant information.",
            "metadata": {"page_number": 1},
            "distance": 0.10,
        },
        {
            "id": "chunk-2",
            "text": "Irrelevant information.",
            "metadata": {"page_number": 2},
            "distance": 0.30,
        },
    ]

    monkeypatch.setattr(
        rag_service,
        "generate_embedding",
        lambda question: [0.1, 0.2, 0.3],
    )

    monkeypatch.setattr(
        rag_service,
        "search_chunks",
        lambda **kwargs: chunks,
    )

    def fake_generate_response(prompt, system_prompt):
        assert "Relevant information." in prompt
        assert "Irrelevant information." not in prompt
        return "Relevant answer."

    monkeypatch.setattr(
        rag_service,
        "generate_response",
        fake_generate_response,
    )

    result = rag_service.ask_question(
        question="Test question?",
        collection_id="collection-a",
    )

    assert result["retrieved_chunks"] == 1
    assert result["sources"] == [{"page_number": 1}]


def test_ask_question_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_service.ask_question(
            question="",
            collection_id="collection-a",
        )


def test_ask_question_rejects_whitespace_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_service.ask_question(
            question="   ",
            collection_id="collection-a",
        )


def test_ask_question_rejects_empty_collection_id():
    with pytest.raises(ValueError, match="Collection ID cannot be empty"):
        rag_service.ask_question(
            question="What is RAG?",
            collection_id="",
        )


def test_ask_question_rejects_whitespace_collection_id():
    with pytest.raises(ValueError, match="Collection ID cannot be empty"):
        rag_service.ask_question(
            question="What is RAG?",
            collection_id="   ",
        )
