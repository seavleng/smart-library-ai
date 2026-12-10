import sqlite3

import pymupdf
import numpy as np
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
