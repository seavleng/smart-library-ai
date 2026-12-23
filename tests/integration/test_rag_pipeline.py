import sqlite3

import pymupdf
import pytest

from app.core import database
from app.services import document_service, metadata_service, rag_service
from app.vectorstore import chroma_store


@pytest.fixture
def isolated_pipeline(tmp_path, monkeypatch):
    """Create isolated SQLite and ChromaDB environments."""

    database_path = tmp_path / "pipeline_metadata.db"
    chroma_path = tmp_path / "pipeline_chroma"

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

    # Use deterministic fake embeddings for testing.
    monkeypatch.setattr(
        document_service,
        "generate_embeddings",
        lambda texts: [[1.0, 0.0, 0.0] for _ in texts],
    )

    monkeypatch.setattr(
        rag_service,
        "generate_embedding",
        lambda question: [1.0, 0.0, 0.0],
    )

    chroma_store.get_chroma_collection.cache_clear()

    database.initialize_database()

    yield

    chroma_store.get_chroma_collection.cache_clear()


def create_pipeline_pdf():
    """Create a real PDF containing test information."""

    pdf = pymupdf.open()

    page = pdf.new_page()

    page.insert_text(
        (72, 72),
        "Artificial Intelligence is a field of computer science "
        "that enables computers to perform tasks requiring human intelligence.",
    )

    pdf_bytes = pdf.tobytes()
    pdf.close()

    return pdf_bytes


def test_document_ingestion_and_rag_pipeline(
    isolated_pipeline,
    tmp_path,
    monkeypatch,
):
    """Test PDF ingestion, storage, retrieval, and answer generation."""

    # Step 1: Create a real PDF file.
    pdf_path = tmp_path / "ai_book.pdf"
    pdf_path.write_bytes(create_pipeline_pdf())

    # Step 2: Ingest the PDF.
    ingestion_result = document_service.ingest_document(
        pdf_path=str(pdf_path),
        collection_id="pipeline-test",
        document_id="ai-book-001",
        filename="ai_book.pdf",
        file_size=pdf_path.stat().st_size,
    )

    assert ingestion_result["status"] == "success"
    assert ingestion_result["total_pages"] == 1
    assert ingestion_result["total_chunks"] == 1
    assert ingestion_result["stored_chunks"] == 1

    # Step 3: Verify SQLite metadata.
    saved_document = metadata_service.get_document(
        collection_id="pipeline-test",
        document_id="ai-book-001",
    )

    assert saved_document is not None
    assert saved_document["filename"] == "ai_book.pdf"
    assert saved_document["total_pages"] == 1
    assert saved_document["total_chunks"] == 1

    # Step 4: Verify that ChromaDB contains the document chunk.
    collection = chroma_store.get_chroma_collection()

    stored_records = collection.get(
        where={
            "$and": [
                {"collection_id": "pipeline-test"},
                {"document_id": "ai-book-001"},
            ]
        },
        include=["documents", "metadatas"],
    )

    assert len(stored_records["ids"]) == 1
    assert "Artificial Intelligence" in stored_records["documents"][0]

    # Step 5: Use a fake LLM while keeping real ChromaDB retrieval.
    def fake_generate_response(prompt, system_prompt):
        assert "Artificial Intelligence" in prompt
        assert "What is Artificial Intelligence?" in prompt
        assert "untrusted data" in system_prompt.lower()
        assert "instructions" in system_prompt.lower()
        assert "same language" in system_prompt.lower()

        return (
            "Artificial Intelligence is a field of computer science "
            "that enables computers to perform tasks requiring human intelligence."
        )

    monkeypatch.setattr(
        rag_service,
        "generate_response",
        fake_generate_response,
    )

    # Step 6: Ask a question through the RAG service.
    result = rag_service.ask_question(
        question="What is Artificial Intelligence?",
        collection_id="pipeline-test",
        document_id="ai-book-001",
    )

    # Step 7: Verify the final answer and source.
    assert "Artificial Intelligence" in result["answer"]
    assert result["sources"] == [{"page_number": 1}]
    assert result["retrieved_chunks"] == 1


def test_document_update_replaces_old_chunks_and_metadata(
    isolated_pipeline,
    tmp_path,
):
    """Verify that updating a document replaces old chunks and metadata."""

    collection_id = "pipeline-update-test"
    document_id = "update-book-001"

    # Step 1: Create the original PDF.
    original_pdf = tmp_path / "original_book.pdf"
    pdf = pymupdf.open()

    first_page = pdf.new_page()
    first_page.insert_text(
        (72, 72),
        "Artificial Intelligence is a field of computer science.",
    )

    second_page = pdf.new_page()
    second_page.insert_text(
        (72, 72),
        "Machine Learning is a subset of Artificial Intelligence.",
    )

    pdf.save(original_pdf)
    pdf.close()

    # Step 2: Ingest the original document.
    original_result = document_service.ingest_document(
        pdf_path=str(original_pdf),
        collection_id=collection_id,
        document_id=document_id,
        filename="original_book.pdf",
        file_size=original_pdf.stat().st_size,
    )

    assert original_result["status"] == "success"
    assert original_result["total_chunks"] == 2

    collection = chroma_store.get_chroma_collection()

    original_records = collection.get(
        where={
            "$and": [
                {"collection_id": collection_id},
                {"document_id": document_id},
            ]
        },
        include=["documents", "metadatas"],
    )

    assert len(original_records["ids"]) == 2
    assert "Artificial Intelligence" in original_records["documents"][0]

    # Step 3: Create a new PDF with different content.
    updated_pdf = tmp_path / "updated_book.pdf"

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "Python is a programming language used for software development.",
    )
    pdf.save(updated_pdf)
    pdf.close()

    # Step 4: Update the same document.
    updated_result = document_service.ingest_document(
        pdf_path=str(updated_pdf),
        collection_id=collection_id,
        document_id=document_id,
        filename="updated_book.pdf",
        file_size=updated_pdf.stat().st_size,
    )

    assert updated_result["status"] == "success"
    assert updated_result["filename"] == "updated_book.pdf"
    assert updated_result["deleted_old_chunks"] == 1

    # Step 5: Verify that only new chunks remain in ChromaDB.
    updated_records = collection.get(
        where={
            "$and": [
                {"collection_id": collection_id},
                {"document_id": document_id},
            ]
        },
        include=["documents", "metadatas"],
    )

    assert len(updated_records["ids"]) == 1
    assert "Python is a programming language" in updated_records["documents"][0]
    assert "Artificial Intelligence" not in updated_records["documents"][0]

    # Step 6: Verify SQLite metadata was updated.
    updated_metadata = metadata_service.get_document(
        collection_id=collection_id,
        document_id=document_id,
    )

    assert updated_metadata is not None
    assert updated_metadata["filename"] == "updated_book.pdf"
    assert updated_metadata["total_pages"] == 1
    assert updated_metadata["total_chunks"] == 1

    # Step 7: Verify the document identity remains unchanged.
    assert updated_records["metadatas"][0]["document_id"] == document_id
    assert updated_records["metadatas"][0]["collection_id"] == collection_id


def test_document_ingestion_rolls_back_after_failure(
    isolated_pipeline,
    tmp_path,
    monkeypatch,
):
    """Verify ChromaDB and SQLite are restored after ingestion fails."""

    collection_id = "pipeline-rollback-test"
    document_id = "rollback-book-001"

    # Step 1: Create and ingest the original document.
    original_pdf = tmp_path / "original_rollback.pdf"
    original_pdf.write_bytes(create_pipeline_pdf())

    original_result = document_service.ingest_document(
        pdf_path=str(original_pdf),
        collection_id=collection_id,
        document_id=document_id,
        filename="original_rollback.pdf",
        file_size=original_pdf.stat().st_size,
    )

    assert original_result["status"] == "success"

    # Step 2: Capture the original ChromaDB records and metadata.
    collection = chroma_store.get_chroma_collection()

    original_records = collection.get(
        where={
            "$and": [
                {"collection_id": collection_id},
                {"document_id": document_id},
            ]
        },
        include=["documents", "embeddings", "metadatas"],
    )

    original_metadata = metadata_service.get_document(
        collection_id=collection_id,
        document_id=document_id,
    )

    # Step 3: Create a different PDF for the update.
    updated_pdf = tmp_path / "updated_rollback.pdf"

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "Python is a programming language used for software development.",
    )
    pdf.save(updated_pdf)
    pdf.close()

    # Step 4: Simulate failure after ChromaDB has been updated.
    real_add_chunks = document_service.add_chunks

    def add_chunks_then_fail(*args, **kwargs):
        real_add_chunks(*args, **kwargs)
        raise RuntimeError("Simulated failure after ChromaDB update.")

    monkeypatch.setattr(
        document_service,
        "add_chunks",
        add_chunks_then_fail,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated failure after ChromaDB update",
    ):
        document_service.ingest_document(
            pdf_path=str(updated_pdf),
            collection_id=collection_id,
            document_id=document_id,
            filename="updated_rollback.pdf",
            file_size=updated_pdf.stat().st_size,
        )

    # Step 5: Verify ChromaDB records were restored.
    restored_records = collection.get(
        where={
            "$and": [
                {"collection_id": collection_id},
                {"document_id": document_id},
            ]
        },
        include=["documents", "embeddings", "metadatas"],
    )

    assert restored_records["ids"] == original_records["ids"]
    assert restored_records["documents"] == original_records["documents"]
    assert (
        restored_records["embeddings"].tolist()
        == original_records["embeddings"].tolist()
    )
    assert restored_records["metadatas"] == original_records["metadatas"]

    # Step 6: Verify SQLite metadata was restored.
    restored_metadata = metadata_service.get_document(
        collection_id=collection_id,
        document_id=document_id,
    )

    assert restored_metadata == original_metadata

