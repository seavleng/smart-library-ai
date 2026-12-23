import sqlite3

import pymupdf
import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.api.routes import document as document_routes
from app.api.routes import rag as rag_routes
from app.core import database
from app.main import app
from app.services import document_service, metadata_service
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


def test_delete_restores_both_stores_and_preserves_created_at(
    api_client,
    monkeypatch,
):
    """Restore ChromaDB and SQLite after metadata deletion partially fails."""

    upload_response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": "delete-test",
            "document_id": "book-rollback",
        },
        files={
            "file": (
                "rollback_book.pdf",
                create_sample_pdf(),
                "application/pdf",
            )
        },
    )

    assert upload_response.status_code == 200

    original_metadata = metadata_service.get_document(
        collection_id="delete-test",
        document_id="book-rollback",
    )
    assert original_metadata is not None

    original_delete_metadata = metadata_service.delete_document_metadata

    def delete_metadata_then_fail(**kwargs):
        original_delete_metadata(**kwargs)
        raise RuntimeError("Simulated failure after SQLite deletion.")

    monkeypatch.setattr(
        document_routes,
        "delete_document_metadata",
        delete_metadata_then_fail,
    )

    delete_response = api_client.delete(
        "/documents/delete-test/book-rollback",
    )

    assert delete_response.status_code == 500

    metadata = metadata_service.get_document(
        collection_id="delete-test",
        document_id="book-rollback",
    )

    assert metadata is not None
    assert metadata["created_at"] == original_metadata["created_at"]

    collection = chroma_store.get_chroma_collection()

    records = collection.get(
        where={
            "$and": [
                {"collection_id": "delete-test"},
                {"document_id": "book-rollback"},
            ]
        },
        include=["documents", "metadatas"],
    )

    assert len(records["ids"]) == metadata["total_chunks"]


def test_delete_attempts_sqlite_restore_when_chroma_restore_fails(
    api_client,
    monkeypatch,
    caplog,
):
    """Attempt SQLite restoration even when ChromaDB restoration fails."""

    upload_response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": "delete-failure-test",
            "document_id": "book-rollback-failure",
        },
        files={
            "file": (
                "rollback_failure.pdf",
                create_sample_pdf(),
                "application/pdf",
            )
        },
    )

    assert upload_response.status_code == 200

    def fail_metadata_deletion(**kwargs):
        raise RuntimeError("Simulated SQLite deletion failure.")

    def fail_chroma_restore(**kwargs):
        raise RuntimeError("Simulated ChromaDB restore failure.")

    original_metadata_restore = metadata_service.restore_document_metadata
    metadata_restore_called = False

    def track_metadata_restore(metadata):
        nonlocal metadata_restore_called
        metadata_restore_called = True
        original_metadata_restore(metadata)

    monkeypatch.setattr(
        document_routes,
        "delete_document_metadata",
        fail_metadata_deletion,
    )

    monkeypatch.setattr(
        document_routes,
        "restore_document_chunks",
        fail_chroma_restore,
    )

    monkeypatch.setattr(
        document_routes,
        "restore_document_metadata",
        track_metadata_restore,
    )

    delete_response = api_client.delete(
        "/documents/delete-failure-test/book-rollback-failure",
    )

    assert delete_response.status_code == 500
    assert metadata_restore_called is True

    assert (
        "Document deletion failed and rollback failed for: ChromaDB"
        in caplog.text
    )
    assert "Manual recovery may be required" in caplog.text

    metadata = metadata_service.get_document(
        collection_id="delete-failure-test",
        document_id="book-rollback-failure",
    )
    assert metadata is not None

def test_upload_rejects_empty_file(api_client):
    """Reject an uploaded file with zero bytes."""

    response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": "api-test",
            "document_id": "empty-book",
        },
        files={
            "file": (
                "empty.pdf",
                b"",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty."


def test_upload_rejects_oversized_file(api_client):
    """Reject a PDF that exceeds the configured upload size limit."""

    response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": "api-test",
            "document_id": "large-book",
        },
        files={
            "file": (
                "large.pdf",
                b"x" * (document_routes.MAX_FILE_SIZE + 1),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "PDF file exceeds the 50 MB limit."
    )


def test_upload_rejects_invalid_file_extension(api_client):
    """Reject files that do not have a PDF extension."""

    response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": "api-test",
            "document_id": "text-book",
        },
        files={
            "file": (
                "document.txt",
                b"This is a text file.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Only PDF files are supported."
    )


def test_upload_cleans_up_temp_file_when_processing_fails(
    api_client,
    monkeypatch,
    tmp_path,
):
    """Clean up the temporary file when document processing fails."""

    monkeypatch.setattr(
        document_routes,
        "UPLOAD_DIR",
        tmp_path,
    )

    def fail_ingestion(**kwargs):
        raise RuntimeError("Simulated ingestion failure.")

    monkeypatch.setattr(
        document_routes,
        "ingest_document",
        fail_ingestion,
    )

    response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": "api-test",
            "document_id": "processing-failure",
        },
        files={
            "file": (
                "failure.pdf",
                b"Fake PDF content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Document processing failed."
    assert list(tmp_path.glob("*.pdf")) == []



def test_get_documents_returns_500_on_internal_error(
    api_client,
    monkeypatch,
    caplog,
):
    """Return HTTP 500 when document listing fails."""

    def fail_list_documents(collection_id=None):
        raise RuntimeError("Simulated database failure.")

    monkeypatch.setattr(
        document_routes,
        "list_documents",
        fail_list_documents,
    )

    response = api_client.get("/documents")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Failed to retrieve documents."
    )
    assert "Failed to retrieve documents." in caplog.text


def test_get_document_details_returns_500_on_internal_error(
    api_client,
    monkeypatch,
    caplog,
):
    """Return HTTP 500 when document retrieval fails."""

    def fail_get_document(collection_id, document_id):
        raise RuntimeError("Simulated database failure.")

    monkeypatch.setattr(
        document_routes,
        "get_document",
        fail_get_document,
    )

    response = api_client.get(
        "/documents/api-test/error-book"
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Failed to retrieve document details."
    )
    assert "Failed to retrieve document details." in caplog.text


@pytest.mark.parametrize(
    "collection_id, document_id, expected_detail",
    [
        ("   ", "valid-book", "Collection ID cannot be empty."),
        ("valid-collection", "   ", "Document ID cannot be empty."),
    ],
)
def test_upload_rejects_blank_ids(
    api_client,
    collection_id,
    document_id,
    expected_detail,
):
    """Reject collection and document IDs containing only whitespace."""

    response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": collection_id,
            "document_id": document_id,
        },
        files={
            "file": (
                "valid.pdf",
                b"Fake PDF content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == expected_detail


@pytest.mark.parametrize(
    "collection_id, document_id, expected_detail",
    [
        ("   ", "valid-book", "Collection ID cannot be empty."),
        ("valid-collection", "   ", "Document ID cannot be empty."),
    ],
)
def test_delete_rejects_blank_ids(
    api_client,
    collection_id,
    document_id,
    expected_detail,
):
    """Reject blank collection and document IDs during deletion."""

    response = api_client.delete(
        f"/documents/{collection_id}/{document_id}"
    )

    assert response.status_code == 400
    assert response.json()["detail"] == expected_detail


def test_delete_returns_error_when_both_rollbacks_fail(
    api_client,
    monkeypatch,
    caplog,
):
    """Report both failed stores when ChromaDB and SQLite rollback fail."""

    upload_response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": "both-rollback-failure",
            "document_id": "book-001",
        },
        files={
            "file": (
                "rollback_failure.pdf",
                create_sample_pdf(),
                "application/pdf",
            )
        },
    )

    assert upload_response.status_code == 200

    def fail_metadata_deletion(**kwargs):
        raise RuntimeError("Simulated SQLite deletion failure.")

    def fail_chroma_restore(**kwargs):
        raise RuntimeError("Simulated ChromaDB restore failure.")

    def fail_metadata_restore(metadata):
        raise RuntimeError("Simulated SQLite restore failure.")

    monkeypatch.setattr(
        document_routes,
        "delete_document_metadata",
        fail_metadata_deletion,
    )
    monkeypatch.setattr(
        document_routes,
        "restore_document_chunks",
        fail_chroma_restore,
    )
    monkeypatch.setattr(
        document_routes,
        "restore_document_metadata",
        fail_metadata_restore,
    )

    response = api_client.delete(
        "/documents/both-rollback-failure/book-001",
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to delete document."
    assert "ChromaDB, SQLite" in caplog.text
    assert "Manual recovery may be required." in caplog.text



def test_upload_logs_temp_file_cleanup_failure(
    api_client,
    monkeypatch,
    tmp_path,
    caplog,
):
    """Log temporary file cleanup failure without masking upload errors."""

    monkeypatch.setattr(
        document_routes,
        "UPLOAD_DIR",
        tmp_path,
    )

    def fail_ingestion(**kwargs):
        raise RuntimeError("Simulated ingestion failure.")

    def fail_unlink(path, *, missing_ok=False):
        raise OSError("Simulated file cleanup failure.")

    monkeypatch.setattr(
        document_routes,
        "ingest_document",
        fail_ingestion,
    )
    monkeypatch.setattr(
        document_routes.Path,
        "unlink",
        fail_unlink,
    )

    response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": "api-test",
            "document_id": "cleanup-failure",
        },
        files={
            "file": (
                "failure.pdf",
                b"Fake PDF content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Document processing failed."
    assert "Failed to remove temporary upload file." in caplog.text

def test_upload_logs_file_close_failure(
    api_client,
    monkeypatch,
    tmp_path,
    caplog,
):
    """Log file close failure without masking upload errors."""

    monkeypatch.setattr(
        document_routes,
        "UPLOAD_DIR",
        tmp_path,
    )

    def fail_ingestion(**kwargs):
        raise RuntimeError("Simulated ingestion failure.")

    original_close = StarletteUploadFile.close
    close_failure_triggered = False

    async def fail_file_close(upload_file):
        nonlocal close_failure_triggered

        if (
            upload_file.filename == "close-failure.pdf"
            and not close_failure_triggered
        ):
            close_failure_triggered = True
            raise OSError("Simulated file close failure.")

        await original_close(upload_file)

    monkeypatch.setattr(
        document_routes,
        "ingest_document",
        fail_ingestion,
    )
    monkeypatch.setattr(
        StarletteUploadFile,
        "close",
        fail_file_close,
    )

    response = api_client.post(
        "/documents/upload",
        data={
            "collection_id": "api-test",
            "document_id": "close-failure",
        },
        files={
            "file": (
                "close-failure.pdf",
                b"Fake PDF content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Document processing failed."
    assert "Failed to close uploaded file." in caplog.text






def test_rag_ask_allows_missing_document_id(api_client, monkeypatch):
    """Allow searching all documents in a collection."""

    def fake_ask_question(**kwargs):
        assert kwargs["collection_id"] == "api-test"
        assert kwargs["document_id"] is None

        return {
            "answer": "Answer from the collection.",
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
            "question": "What is AI?",
            "collection_id": "api-test",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Answer from the collection."
