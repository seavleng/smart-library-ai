import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from app.core.config import get_settings
from app.services.document_service import ingest_document
from app.services.metadata_service import (
    delete_document_metadata,
    get_document,
    list_documents,
    restore_document_metadata,
)
from app.services.pdf_exceptions import InvalidPDFError
from app.vectorstore.chroma_store import delete_document as delete_document_chunks
from app.vectorstore.chroma_store import (
    get_chroma_collection,
    restore_document_chunks,
)

logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

UPLOAD_DIR = get_settings().upload_dir

MAX_FILE_SIZE = get_settings().max_file_size


@router.get("")
def get_documents(
    collection_id: str | None = Query(default=None),
):
    """
    List documents using SQLite metadata.
    """

    try:
        documents = list_documents(
            collection_id=collection_id,
        )

        return {
            "total_documents": len(documents),
            "documents": documents,
        }

    except Exception as error:
        logger.exception("Failed to retrieve documents.")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve documents.",
        ) from error


@router.get("/{collection_id}/{document_id}")
def get_document_details(
    collection_id: str,
    document_id: str,
):
    """
    Retrieve one document's metadata.
    """

    try:
        document = get_document(
            collection_id=collection_id,
            document_id=document_id,
        )

        if document is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

        return document

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Failed to retrieve document details.")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve document details.",
        ) from error


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    collection_id: str = Form(...),
    document_id: str = Form(...),
):
    """
    Upload a PDF and process it into ChromaDB and SQLite.
    """

    temp_path = None

    try:
        if not collection_id.strip():
            raise HTTPException(
                status_code=400,
                detail="Collection ID cannot be empty.",
            )

        if not document_id.strip():
            raise HTTPException(
                status_code=400,
                detail="Document ID cannot be empty.",
            )

        filename = Path(file.filename or "").name

        if Path(filename).suffix.lower() != ".pdf":
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported.",
            )

        UPLOAD_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        temp_path = UPLOAD_DIR / f"{uuid4().hex}.pdf"

        file_size = 0

        with temp_path.open("wb") as output_file:
            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                file_size += len(chunk)

                if file_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="PDF file exceeds the 50 MB limit.",
                    )

                output_file.write(chunk)

        if file_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        result = ingest_document(
            pdf_path=str(temp_path),
            collection_id=collection_id,
            document_id=document_id,
            filename=filename,
            file_size=file_size,
        )

        return {
            "message": "Document uploaded and processed successfully.",
            **result,
        }

    except HTTPException:
        raise

    except InvalidPDFError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Document processing failed.")

        raise HTTPException(
            status_code=500,
            detail="Document processing failed.",
        ) from error

    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Failed to remove temporary upload file.")

        try:
            await file.close()
        except Exception:
            logger.exception("Failed to close uploaded file.")


@router.delete("/{collection_id}/{document_id}")
def remove_document(
    collection_id: str,
    document_id: str,
):
    """
    Delete document chunks from ChromaDB
    and metadata from SQLite with rollback support.
    """

    if not collection_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Collection ID cannot be empty.",
        )

    if not document_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Document ID cannot be empty.",
        )

    try:
        document = get_document(
            collection_id=collection_id,
            document_id=document_id,
        )

        if document is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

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

        try:
            delete_document_chunks(
                collection_id=collection_id,
                document_id=document_id,
            )

            delete_document_metadata(
                collection_id=collection_id,
                document_id=document_id,
            )

        except Exception as deletion_error:
            rollback_errors = []

            try:
                restore_document_chunks(
                    collection_id=collection_id,
                    document_id=document_id,
                    previous_records=previous_records,
                )
            except Exception as rollback_error:
                rollback_errors.append(("ChromaDB", rollback_error))

            try:
                restore_document_metadata(document)
            except Exception as rollback_error:
                rollback_errors.append(("SQLite", rollback_error))

            if rollback_errors:
                failed_stores = ", ".join(
                    store for store, _ in rollback_errors
                )

                error = RuntimeError(
                    "Document deletion failed and rollback failed for: "
                    f"{failed_stores}. Manual recovery may be required."
                )

                for store, rollback_error in rollback_errors:
                    error.add_note(
                        f"{store} rollback error: {rollback_error}"
                    )

                raise error from deletion_error

            raise

        return {
            "message": "Document deleted successfully.",
            "collection_id": collection_id,
            "document_id": document_id,
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Failed to delete document.")

        raise HTTPException(
            status_code=500,
            detail="Failed to delete document.",
        ) from error
