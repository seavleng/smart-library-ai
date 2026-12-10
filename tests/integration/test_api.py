import sqlite3

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core import database
from app.services import document_service, metadata_service
from app.api.routes import document as document_routes
from app.vectorstore import chroma_store


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    """Create an isolated environment for API integration tests."""

    database_path = tmp_path / "test_metadata.db"
    chroma_path = tmp_path / "test_chroma"
    upload_path = tmp_path / "uploads"

    def get_test_connection():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(database, "DATABASE_DIR", tmp_path)
    monkeypatch.setattr(database, "DATABASE_PATH", database_path)

    monkeypatch.setattr(
        metadata_service,
        "get_database_connection",
        get_test_connection,
    )

    monkeypatch.setattr(
        chroma_store,
        "CHROMA_PATH",
        chroma_path,
    )

    monkeypatch.setattr(
        document_routes,
        "UPLOAD_DIR",
        upload_path,
    )

    def fake_generate_embeddings(texts):
        return [
            [1.0, 0.0, 0.0]
            for _ in texts
        ]

    monkeypatch.setattr(
        document_service,
        "generate_embeddings",
        fake_generate_embeddings,
    )

    chroma_store.get_chroma_collection.cache_clear()

    with TestClient(app) as client:
        yield client

    chroma_store.get_chroma_collection.cache_clear()


def create_sample_pdf():
    """Create a real one-page PDF and return its bytes."""

    pdf = pymupdf.open()

    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "Artificial Intelligence helps computers perform intelligent tasks.",
    )

    pdf_bytes = pdf.tobytes()
    pdf.close()

    return pdf_bytes


def test_health_endpoint(api_client):
    """Verify that the API health endpoint works."""

    response = api_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "smart-library-ai",
    }


def test_document_upload_and_lifecycle(api_client):
    """Test upload, list, retrieve, and delete through HTTP API."""

    pdf_bytes = create_sample_pdf()

    upload_response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": "api-test",
            "document_id": "book-001",
        },
        files={
            "file": (
                "test_book.pdf",
                pdf_bytes,
                "application/pdf",
            )
        },
    )

    assert upload_response.status_code == 200

    upload_data = upload_response.json()

    assert upload_data["status"] == "success"
    assert upload_data["collection_id"] == "api-test"
    assert upload_data["document_id"] == "book-001"
    assert upload_data["total_pages"] == 1
    assert upload_data["total_chunks"] == 1

    # Test document listing.
    list_response = api_client.get(
        "/documents",
        params={"collection_id": "api-test"},
    )

    assert list_response.status_code == 200

    list_data = list_response.json()

    assert list_data["total_documents"] == 1
    assert list_data["documents"][0]["document_id"] == "book-001"

    # Test document details.
    detail_response = api_client.get(
        "/documents/api-test/book-001",
    )

    assert detail_response.status_code == 200

    detail_data = detail_response.json()

    assert detail_data["filename"] == "test_book.pdf"
    assert detail_data["total_pages"] == 1
    assert detail_data["total_chunks"] == 1

    # Test document deletion.
    delete_response = api_client.delete(
        "/documents/api-test/book-001",
    )

    assert delete_response.status_code == 200
    assert delete_response.json()["document_id"] == "book-001"

    # Verify that the document is gone.
    missing_response = api_client.get(
        "/documents/api-test/book-001",
    )

    assert missing_response.status_code == 404

    list_after_delete = api_client.get(
        "/documents",
        params={"collection_id": "api-test"},
    )

    assert list_after_delete.json()["total_documents"] == 0


def test_upload_rejects_invalid_pdf(api_client):
    """Reject an uploaded file that is not a valid PDF."""

    response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": "api-test",
            "document_id": "invalid-book",
        },
        files={
            "file": (
                "invalid.pdf",
                b"This is not a valid PDF file.",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


def test_document_details_returns_404_for_missing_document(api_client):
    """Return 404 when the requested document does not exist."""

    response = api_client.get(
        "/documents/api-test/missing-book",
    )

    assert response.status_code == 404


def test_delete_returns_404_for_missing_document(api_client):
    """Return 404 when deleting a document that does not exist."""

    response = api_client.delete(
        "/documents/api-test/missing-book",
    )

    assert response.status_code == 404

from app.api.routes import rag as rag_routes


def test_rag_ask_returns_answer_and_sources(api_client, monkeypatch):
    """Return an answer and source pages for a valid request."""

    def fake_ask_question(**kwargs):
        assert kwargs["question"] == "What is Artificial Intelligence?"
        assert kwargs["collection_id"] == "api-test"
        assert kwargs["document_id"] == "book-001"
        assert kwargs["top_k"] == 5

        return {
            "answer": "Artificial Intelligence is a field of computer science.",
            "sources": [{"page_number": 1}],
            "retrieved_chunks": 1,
        }

    monkeypatch.setattr(
        rag_routes,
        "ask_question",
        fake_ask_question,
    )

    response = api_client.post(
        "/rag/ask",
        json={
            "question": "What is Artificial Intelligence?",
            "collection_id": "api-test",
            "document_id": "book-001",
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == (
        "Artificial Intelligence is a field of computer science."
    )
    assert data["sources"] == [{"page_number": 1}]
    assert data["retrieved_chunks"] == 1


def test_rag_ask_rejects_invalid_top_k(api_client):
    """Reject top_k values outside the allowed range."""

    response = api_client.post(
        "/rag/ask",
        json={
            "question": "What is AI?",
            "collection_id": "api-test",
            "top_k": 0,
        },
    )

    assert response.status_code == 422


def test_rag_ask_rejects_missing_question(api_client):
    """Reject a request without the required question field."""

    response = api_client.post(
        "/rag/ask",
        json={
            "collection_id": "api-test",
        },
    )

    assert response.status_code == 422


def test_rag_ask_returns_400_for_value_error(
    api_client,
    monkeypatch,
):
    """Convert service validation errors into HTTP 400."""

    def fake_ask_question(**kwargs):
        raise ValueError("Question cannot be empty.")

    monkeypatch.setattr(
        rag_routes,
        "ask_question",
        fake_ask_question,
    )

    response = api_client.post(
        "/rag/ask",
        json={
            "question": "   ",
            "collection_id": "api-test",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Question cannot be empty."


def test_rag_ask_returns_500_for_internal_error(
    api_client,
    monkeypatch,
):
    """Hide internal service errors from API clients."""

    def fake_ask_question(**kwargs):
        raise RuntimeError("Internal database error.")

    monkeypatch.setattr(
        rag_routes,
        "ask_question",
        fake_ask_question,
    )

    response = api_client.post(
        "/rag/ask",
        json={
            "question": "What is AI?",
            "collection_id": "api-test",
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to generate an answer."
