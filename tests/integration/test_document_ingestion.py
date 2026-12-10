import sqlite3

import numpy as np
import pymupdf
import pytest

from app.services import document_service, metadata_service
from app.core import database
from app.vectorstore import chroma_store


@pytest.fixture
def isolated_environment(tmp_path, monkeypatch):
    """Create isolated SQLite and ChromaDB databases."""

    database_path = tmp_path / "test_metadata.db"
    chroma_path = tmp_path / "test_chroma"

    def get_test_connection():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(
        database,
        "DATABASE_DIR",
        tmp_path,
    )

    monkeypatch.setattr(
        database,
        "DATABASE_PATH",
        database_path,
    )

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
        document_service,
        "get_document",
        metadata_service.get_document,
    )

    monkeypatch.setattr(
        document_service,
        "save_document",
        metadata_service.save_document,
    )

    monkeypatch.setattr(
        document_service,
        "delete_document_metadata",
        metadata_service.delete_document_metadata,
    )

    database.initialize_database()
    chroma_store.get_chroma_collection.cache_clear()

    yield

    chroma_store.get_chroma_collection.cache_clear()


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a real two-page PDF for ingestion testing."""

    pdf_path = tmp_path / "integration_book.pdf"

    pdf = pymupdf.open()

    page1 = pdf.new_page()
    page1.insert_text(
        (72, 72),
        "Artificial Intelligence is a field of computer science.",
    )

    page2 = pdf.new_page()
    page2.insert_text(
        (72, 72),
        "Machine Learning is a subset of Artificial Intelligence.",
    )

    pdf.save(pdf_path)
    pdf.close()

    return pdf_path


def test_ingest_document_end_to_end(
    isolated_environment,
    sample_pdf,
    monkeypatch,
):
    """Test PDF ingestion through ChromaDB and SQLite."""

    def fake_generate_embeddings(texts):
        return [
            np.array(
                [1.0, 0.0, 0.0],
                dtype=np.float32,
            ).tolist()
            for _ in texts
        ]

    monkeypatch.setattr(
        document_service,
        "generate_embeddings",
        fake_generate_embeddings,
    )

    result = document_service.ingest_document(
        pdf_path=str(sample_pdf),
        collection_id="integration-test",
        document_id="book-001",
        filename="integration_book.pdf",
        file_size=sample_pdf.stat().st_size,
    )

    assert result["status"] == "success"
    assert result["total_pages"] == 2
    assert result["total_chunks"] == 2
    assert result["stored_chunks"] == 2

    # Verify ChromaDB records.
    collection = chroma_store.get_chroma_collection()

    records = collection.get(
        where={
            "$and": [
                {"collection_id": "integration-test"},
                {"document_id": "book-001"},
            ]
        },
        include=["documents", "metadatas"],
    )

    assert len(records["ids"]) == 2
    assert len(records["documents"]) == 2

    # Verify SQLite metadata.
    document = metadata_service.get_document(
        "integration-test",
        "book-001",
    )

    assert document is not None
    assert document["filename"] == "integration_book.pdf"
    assert document["total_pages"] == 2
    assert document["total_chunks"] == 2
    assert document["status"] == "completed"

def test_ingest_document_rejects_pdf_without_text(
    isolated_environment,
    tmp_path,
):
    """Reject a PDF with no extractable text."""

    from app.services.pdf_exceptions import InvalidPDFError

    pdf_path = tmp_path / "empty_text.pdf"

    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(pdf_path)
    pdf.close()

    with pytest.raises(InvalidPDFError):
        document_service.ingest_document(
            pdf_path=str(pdf_path),
            collection_id="integration-test",
            document_id="empty-book",
            filename="empty_text.pdf",
            file_size=pdf_path.stat().st_size,
        )

    # No ChromaDB records should be created.
    collection = chroma_store.get_chroma_collection()
    assert collection.count() == 0

    # No SQLite metadata should be created.
    document = metadata_service.get_document(
        "integration-test",
        "empty-book",
    )

    assert document is None

def test_reingestion_removes_stale_chunks(
    isolated_environment,
    sample_pdf,
    tmp_path,
    monkeypatch,
):
    """Update an existing document and remove outdated chunks."""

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

    # First ingestion: two-page PDF.
    first_result = document_service.ingest_document(
        pdf_path=str(sample_pdf),
        collection_id="integration-test",
        document_id="book-update",
        filename="old_book.pdf",
        file_size=sample_pdf.stat().st_size,
    )

    assert first_result["total_chunks"] == 2

    # Create a new one-page PDF.
    updated_pdf = tmp_path / "updated_book.pdf"

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "Deep Learning is a subset of Machine Learning.",
    )
    pdf.save(updated_pdf)
    pdf.close()

    # Second ingestion: replace the same document.
    second_result = document_service.ingest_document(
        pdf_path=str(updated_pdf),
        collection_id="integration-test",
        document_id="book-update",
        filename="updated_book.pdf",
        file_size=updated_pdf.stat().st_size,
    )

    assert second_result["status"] == "success"
    assert second_result["total_pages"] == 1
    assert second_result["total_chunks"] == 1
    assert second_result["stored_chunks"] == 1
    assert second_result["deleted_old_chunks"] == 1

    # Verify that only the new chunk remains.
    collection = chroma_store.get_chroma_collection()

    records = collection.get(
        where={
            "$and": [
                {"collection_id": "integration-test"},
                {"document_id": "book-update"},
            ]
        },
        include=["documents", "metadatas"],
    )

    assert len(records["ids"]) == 1
    assert "Deep Learning" in records["documents"][0]

    # Verify that SQLite contains updated metadata.
    document = metadata_service.get_document(
        "integration-test",
        "book-update",
    )

    assert document is not None
    assert document["filename"] == "updated_book.pdf"
    assert document["total_pages"] == 1
    assert document["total_chunks"] == 1
    assert document["status"] == "completed"
