import sqlite3

import numpy as np
import pymupdf
import pytest

from app.core import database
from app.services import document_service, metadata_service
from app.vectorstore import chroma_store


@pytest.fixture
def rollback_environment(tmp_path, monkeypatch):
    """Create isolated databases for rollback testing."""

    database_path = tmp_path / "rollback_metadata.db"
    chroma_path = tmp_path / "rollback_chroma"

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
        document_service,
        "generate_embeddings",
        lambda texts: [
            [1.0, 0.0, 0.0]
            for _ in texts
        ],
    )

    chroma_store.get_chroma_collection.cache_clear()

    database.initialize_database()

    yield

    chroma_store.get_chroma_collection.cache_clear()


def create_pdf(path, content):
    """Create a one-page PDF with supplied text."""

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), content)

    pdf.save(path)
    pdf.close()

    return path


def get_document_records(collection, collection_id, document_id):
    """Retrieve all stored ChromaDB records for a document."""

    return collection.get(
        where={
            "$and": [
                {"collection_id": collection_id},
                {"document_id": document_id},
            ]
        },
        include=[
            "documents",
            "embeddings",
            "metadatas",
        ],
    )


def test_ingestion_rolls_back_after_metadata_failure(
    rollback_environment,
    tmp_path,
    monkeypatch,
):
    """Restore old ChromaDB records and SQLite metadata after failure."""

    collection_id = "rollback-test"
    document_id = "book-001"

    # Step 1: Create and ingest the original PDF.
    original_pdf = create_pdf(
        str(tmp_path / "original.pdf"),
        "Original document contains information about Python.",
    )

    document_service.ingest_document(
        pdf_path=str(original_pdf),
        collection_id=collection_id,
        document_id=document_id,
        filename="original.pdf",
        file_size=1000,
    )

    collection = chroma_store.get_chroma_collection()

    original_records = get_document_records(
        collection,
        collection_id,
        document_id,
    )

    original_metadata = metadata_service.get_document(
        collection_id,
        document_id,
    )

    assert len(original_records["ids"]) == 1
    assert original_metadata["filename"] == "original.pdf"

    # Step 2: Create a new PDF for updating the same document.
    updated_pdf = create_pdf(
        str(tmp_path / "updated.pdf"),
        "Updated document contains information about Java programming.",
    )

    # Step 3: Simulate a failure when saving new SQLite metadata.
    original_save_document = document_service.save_document
    failure_triggered = False

    def failing_save_document(**kwargs):
        nonlocal failure_triggered

        if not failure_triggered:
            failure_triggered = True
            raise RuntimeError("Simulated SQLite metadata failure.")

        # Allow rollback to restore the original metadata.
        return original_save_document(**kwargs)

    monkeypatch.setattr(
        document_service,
        "save_document",
        failing_save_document,
    )

    # Step 4: Run ingestion and expect the simulated failure.
    with pytest.raises(
        RuntimeError,
        match="Simulated SQLite metadata failure",
    ):
        document_service.ingest_document(
            pdf_path=str(updated_pdf),
            collection_id=collection_id,
            document_id=document_id,
            filename="updated.pdf",
            file_size=2000,
        )

    # Step 5: Verify ChromaDB records were restored.
    restored_records = get_document_records(
        collection,
        collection_id,
        document_id,
    )

    assert restored_records["ids"] == original_records["ids"]
    assert restored_records["documents"] == original_records["documents"]
    assert restored_records["metadatas"] == original_records["metadatas"]
    assert np.array_equal(
        restored_records["embeddings"],
        original_records["embeddings"],
    )

    # Step 6: Verify SQLite metadata was not changed.
    restored_metadata = metadata_service.get_document(
        collection_id,
        document_id,
    )

    assert restored_metadata == original_metadata

def test_ingestion_reports_chroma_rollback_failure(
    rollback_environment,
    tmp_path,
    monkeypatch,
):
    """Report an error when ChromaDB rollback also fails."""

    collection_id = "rollback-failure-test"
    document_id = "book-rollback-failure"

    original_pdf = create_pdf(
        str(tmp_path / "original.pdf"),
        "Original document contains information about Python.",
    )

    document_service.ingest_document(
        pdf_path=str(original_pdf),
        collection_id=collection_id,
        document_id=document_id,
        filename="original.pdf",
        file_size=1000,
    )

    updated_pdf = create_pdf(
        str(tmp_path / "updated.pdf"),
        "Updated document contains information about Java.",
    )

    real_add_chunks = document_service.add_chunks

    def add_chunks_then_fail(*args, **kwargs):
        real_add_chunks(*args, **kwargs)
        raise RuntimeError("Simulated ingestion failure.")

    def fail_chroma_rollback(*args, **kwargs):
        raise RuntimeError("Simulated ChromaDB rollback failure.")

    monkeypatch.setattr(
        document_service,
        "add_chunks",
        add_chunks_then_fail,
    )

    monkeypatch.setattr(
        document_service,
        "restore_document_chunks",
        fail_chroma_rollback,
    )

    with pytest.raises(
        RuntimeError,
        match="Ingestion failed and rollback failed for: ChromaDB",
    ):
        document_service.ingest_document(
            pdf_path=str(updated_pdf),
            collection_id=collection_id,
            document_id=document_id,
            filename="updated.pdf",
            file_size=2000,
        )

def test_ingestion_reports_sqlite_rollback_failure(
    rollback_environment,
    tmp_path,
    monkeypatch,
):
    """Report an error when SQLite metadata rollback fails."""

    collection_id = "sqlite-rollback-failure"
    document_id = "book-sqlite-rollback-failure"

    original_pdf = create_pdf(
        str(tmp_path / "original_sqlite.pdf"),
        "Original document contains information about Python.",
    )

    document_service.ingest_document(
        pdf_path=str(original_pdf),
        collection_id=collection_id,
        document_id=document_id,
        filename="original.pdf",
        file_size=1000,
    )

    updated_pdf = create_pdf(
        str(tmp_path / "updated_sqlite.pdf"),
        "Updated document contains information about Java.",
    )

    def fail_metadata_save(**kwargs):
        raise RuntimeError("Simulated metadata save failure.")

    def fail_metadata_rollback(metadata):
        raise RuntimeError("Simulated SQLite rollback failure.")

    monkeypatch.setattr(
        document_service,
        "save_document",
        fail_metadata_save,
    )

    monkeypatch.setattr(
        document_service,
        "restore_document_metadata",
        fail_metadata_rollback,
    )

    with pytest.raises(
        RuntimeError,
        match="Ingestion failed and rollback failed for: SQLite",
    ):
        document_service.ingest_document(
            pdf_path=str(updated_pdf),
            collection_id=collection_id,
            document_id=document_id,
            filename="updated.pdf",
            file_size=2000,
        )

def test_ingestion_rollback_preserves_created_at_after_metadata_deletion(
    rollback_environment,
    tmp_path,
    monkeypatch,
):
    """Restore original metadata and created_at after deletion and failure."""

    collection_id = "created-at-rollback"
    document_id = "book-created-at"

    original_pdf = create_pdf(
        str(tmp_path / "original_created_at.pdf"),
        "Original document contains information about Python.",
    )

    document_service.ingest_document(
        pdf_path=str(original_pdf),
        collection_id=collection_id,
        document_id=document_id,
        filename="original.pdf",
        file_size=1000,
    )

    original_metadata = metadata_service.get_document(
        collection_id,
        document_id,
    )

    original_created_at = original_metadata["created_at"]

    updated_pdf = create_pdf(
        str(tmp_path / "updated_created_at.pdf"),
        "Updated document contains information about Java.",
    )

    def delete_metadata_then_fail(**kwargs):
        metadata_service.delete_document_metadata(
            collection_id=kwargs["collection_id"],
            document_id=kwargs["document_id"],
        )

        raise RuntimeError(
            "Simulated failure after deleting existing metadata."
        )

    monkeypatch.setattr(
        document_service,
        "save_document",
        delete_metadata_then_fail,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated failure after deleting existing metadata",
    ):
        document_service.ingest_document(
            pdf_path=str(updated_pdf),
            collection_id=collection_id,
            document_id=document_id,
            filename="updated.pdf",
            file_size=2000,
        )

    restored_metadata = metadata_service.get_document(
        collection_id,
        document_id,
    )

    assert restored_metadata == original_metadata
    assert restored_metadata["created_at"] == original_created_at
