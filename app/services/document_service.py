from app.services.embedding_service import generate_embeddings
from app.services.metadata_service import (
    delete_document_metadata,
    get_document,
    restore_document_metadata,
    save_document,
)
from app.services.pdf_exceptions import InvalidPDFError
from app.services.pdf_extractor import extract_pdf_pages
from app.services.text_chunker import chunk_pages
from app.vectorstore.chroma_store import (
    add_chunks,
    get_chroma_collection,
    restore_document_chunks,
)


def ingest_document(
    pdf_path: str,
    collection_id: str,
    document_id: str,
    filename: str,
    file_size: int,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> dict:
    """
    Process a PDF document and store its chunks,
    embeddings, and metadata.

    Restore previous data if an update fails.
    """

    if not collection_id.strip():
        raise ValueError("Collection ID cannot be empty.")

    if not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    if not filename.strip():
        raise ValueError("Filename cannot be empty.")

    if file_size <= 0:
        raise ValueError("File size must be greater than 0.")

    # Step 1: Extract text from PDF pages.
    pages = extract_pdf_pages(pdf_path)

    # Step 2: Split extracted text into chunks.
    chunks = chunk_pages(
        pages=pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not chunks:
        raise InvalidPDFError(
            "No extractable text found in the PDF document."
        )

    # Step 3: Generate embeddings.
    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = generate_embeddings(texts)

    # Step 4: Prepare backup of existing ChromaDB records.
    collection = get_chroma_collection()

    previous_records = collection.get(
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

    previous_metadata = get_document(
        collection_id=collection_id,
        document_id=document_id,
    )

    # Step 5: Prepare the IDs expected after ingestion.
    expected_ids = {
        f"{collection_id}:{document_id}:{chunk['chunk_id']}"
        for chunk in chunks
    }

    previous_ids = set(previous_records["ids"])

    stale_ids = list(
        previous_ids - expected_ids
    )

    # Step 6: Update ChromaDB and SQLite.
    try:
        stored_count = add_chunks(
            collection_id=collection_id,
            document_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
        )

        save_document(
            collection_id=collection_id,
            document_id=document_id,
            filename=filename,
            file_size=file_size,
            total_pages=len(pages),
            total_chunks=len(chunks),
            status="completed",
        )

        # Delete outdated chunks only after metadata is saved.
        if stale_ids:
            collection.delete(
                ids=stale_ids,
            )

    except Exception as original_error:
        rollback_errors = []

        # Step 7: Restore previous ChromaDB records.
        try:
            restore_document_chunks(
                collection_id=collection_id,
                document_id=document_id,
                previous_records=previous_records,
            )
        except Exception as rollback_error:
            rollback_errors.append(
                ("ChromaDB", rollback_error)
            )

        # Step 8: Restore previous SQLite metadata independently.
        try:
            if previous_metadata is None:
                delete_document_metadata(
                    collection_id=collection_id,
                    document_id=document_id,
                )
            else:
                restore_document_metadata(previous_metadata)
        except Exception as rollback_error:
            rollback_errors.append(
                ("SQLite", rollback_error)
            )

        if rollback_errors:
            failed_stores = ", ".join(
                store_name
                for store_name, _ in rollback_errors
            )

            recovery_error = RuntimeError(
                "Ingestion failed and rollback failed for: "
                f"{failed_stores}. Manual recovery may be required."
            )

            for store_name, rollback_error in rollback_errors:
                recovery_error.add_note(
                    f"{store_name} rollback error: {rollback_error!r}"
                )

            raise recovery_error from original_error

        raise

    # Step 9: Return ingestion information.
    return {
        "collection_id": collection_id,
        "document_id": document_id,
        "filename": filename,
        "file_size": file_size,
        "total_pages": len(pages),
        "total_chunks": len(chunks),
        "stored_chunks": stored_count,
        "deleted_old_chunks": len(stale_ids),
        "status": "success",
    }
