from app.services.pdf_extractor import extract_pdf_pages
from app.services.pdf_exceptions import InvalidPDFError
from app.services.text_chunker import chunk_pages
from app.services.embedding_service import generate_embeddings
from app.services.metadata_service import (
    delete_document_metadata,
    get_document,
    save_document,
)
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
        # Step 7: Restore previous ChromaDB records.
        try:
            restore_document_chunks(
                collection_id=collection_id,
                document_id=document_id,
                previous_records=previous_records,
            )
        except Exception as rollback_error:
            raise RuntimeError(
                "Ingestion failed and ChromaDB rollback also failed. "
                "Manual recovery may be required."
            ) from rollback_error

        # Step 8: Restore previous SQLite metadata.
        try:
            if previous_metadata is None:
                delete_document_metadata(
                    collection_id=collection_id,
                    document_id=document_id,
                )
            else:
                save_document(
                    collection_id=collection_id,
                    document_id=document_id,
                    filename=previous_metadata["filename"],
                    file_size=previous_metadata["file_size"],
                    total_pages=previous_metadata["total_pages"],
                    total_chunks=previous_metadata["total_chunks"],
                    status=previous_metadata["status"],
                )
        except Exception as rollback_error:
            raise RuntimeError(
                "ChromaDB was restored, but SQLite metadata rollback failed. "
                "Manual recovery may be required."
            ) from rollback_error

        raise original_error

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

