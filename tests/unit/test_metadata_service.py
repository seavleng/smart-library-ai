import sqlite3

import pytest

from app.services import metadata_service


@pytest.fixture
def test_database(tmp_path, monkeypatch):
    """Create an isolated SQLite database for each test."""

    database_path = tmp_path / "test_metadata.db"

    def get_test_connection():
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(
        metadata_service,
        "get_database_connection",
        get_test_connection,
    )

    connection = get_test_connection()

    connection.execute(
        """
        CREATE TABLE documents (
            collection_id TEXT NOT NULL,
            document_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            total_pages INTEGER NOT NULL,
            total_chunks INTEGER NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (collection_id, document_id)
        )
        """
    )

    connection.commit()
    connection.close()

    return database_path


def test_save_document(test_database):
    metadata_service.save_document(
        collection_id="test-collection",
        document_id="doc-001",
        filename="book.pdf",
        file_size=1024,
        total_pages=5,
        total_chunks=10,
    )

    document = metadata_service.get_document(
        "test-collection",
        "doc-001",
    )

    assert document is not None
    assert document["filename"] == "book.pdf"
    assert document["file_size"] == 1024
    assert document["total_pages"] == 5
    assert document["total_chunks"] == 10
    assert document["status"] == "completed"


def test_get_missing_document_returns_none(test_database):
    document = metadata_service.get_document(
        "test-collection",
        "missing-doc",
    )

    assert document is None


def test_list_documents(test_database):
    metadata_service.save_document(
        "collection-a",
        "doc-001",
        "book1.pdf",
        1000,
        5,
        10,
    )

    metadata_service.save_document(
        "collection-b",
        "doc-002",
        "book2.pdf",
        2000,
        8,
        15,
    )

    documents = metadata_service.list_documents()

    assert len(documents) == 2


def test_list_documents_by_collection(test_database):
    metadata_service.save_document(
        "collection-a",
        "doc-001",
        "book1.pdf",
        1000,
        5,
        10,
    )

    metadata_service.save_document(
        "collection-b",
        "doc-002",
        "book2.pdf",
        2000,
        8,
        15,
    )

    documents = metadata_service.list_documents(
        collection_id="collection-a",
    )

    assert len(documents) == 1
    assert documents[0]["collection_id"] == "collection-a"
    assert documents[0]["document_id"] == "doc-001"


def test_update_existing_document(test_database):
    metadata_service.save_document(
        "test-collection",
        "doc-001",
        "old_book.pdf",
        1000,
        5,
        10,
    )

    metadata_service.save_document(
        "test-collection",
        "doc-001",
        "new_book.pdf",
        2000,
        8,
        15,
        status="updated",
    )

    documents = metadata_service.list_documents(
        collection_id="test-collection",
    )

    assert len(documents) == 1
    assert documents[0]["filename"] == "new_book.pdf"
    assert documents[0]["file_size"] == 2000
    assert documents[0]["total_pages"] == 8
    assert documents[0]["total_chunks"] == 15
    assert documents[0]["status"] == "updated"


def test_delete_document_metadata(test_database):
    metadata_service.save_document(
        "test-collection",
        "doc-001",
        "book.pdf",
        1000,
        5,
        10,
    )

    metadata_service.delete_document_metadata(
        "test-collection",
        "doc-001",
    )

    document = metadata_service.get_document(
        "test-collection",
        "doc-001",
    )

    assert document is None
