from app.core.database import get_database_connection


def save_document(
    collection_id: str,
    document_id: str,
    filename: str,
    file_size: int,
    total_pages: int,
    total_chunks: int,
    status: str = "completed",
) -> None:
    """
    Save or update document metadata in SQLite.
    """

    connection = get_database_connection()

    try:
        connection.execute(
            """
            INSERT INTO documents (
                collection_id,
                document_id,
                filename,
                file_size,
                total_pages,
                total_chunks,
                status,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(collection_id, document_id)
            DO UPDATE SET
                filename = excluded.filename,
                file_size = excluded.file_size,
                total_pages = excluded.total_pages,
                total_chunks = excluded.total_chunks,
                status = excluded.status
            """,
            (
                collection_id,
                document_id,
                filename,
                file_size,
                total_pages,
                total_chunks,
                status,
            ),
        )

        connection.commit()

    finally:
        connection.close()


def get_document(
    collection_id: str,
    document_id: str,
) -> dict | None:
    """
    Retrieve one document's metadata.
    """

    connection = get_database_connection()

    try:
        row = connection.execute(
            """
            SELECT *
            FROM documents
            WHERE collection_id = ?
              AND document_id = ?
            """,
            (collection_id, document_id),
        ).fetchone()

        return dict(row) if row else None

    finally:
        connection.close()


def list_documents(
    collection_id: str | None = None,
) -> list[dict]:
    """
    Retrieve document metadata, optionally filtered by collection.
    """

    connection = get_database_connection()

    try:
        if collection_id:
            rows = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE collection_id = ?
                ORDER BY created_at DESC
                """,
                (collection_id,),
            ).fetchall()

        else:
            rows = connection.execute(
                """
                SELECT *
                FROM documents
                ORDER BY created_at DESC
                """
            ).fetchall()

        return [dict(row) for row in rows]

    finally:
        connection.close()


def delete_document_metadata(
    collection_id: str,
    document_id: str,
) -> None:
    """
    Delete document metadata from SQLite.
    """

    connection = get_database_connection()

    try:
        connection.execute(
            """
            DELETE FROM documents
            WHERE collection_id = ?
              AND document_id = ?
            """,
            (collection_id, document_id),
        )

        connection.commit()

    finally:
        connection.close()


def restore_document_metadata(metadata: dict) -> None:
    """
    Restore document metadata in SQLite, preserving the original timestamp.
    """

    connection = get_database_connection()

    try:
        connection.execute(
            """
            INSERT INTO documents (
                collection_id,
                document_id,
                filename,
                file_size,
                total_pages,
                total_chunks,
                status,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(collection_id, document_id)
            DO UPDATE SET
                filename = excluded.filename,
                file_size = excluded.file_size,
                total_pages = excluded.total_pages,
                total_chunks = excluded.total_chunks,
                status = excluded.status,
                created_at = excluded.created_at
            """,
            (
                metadata["collection_id"],
                metadata["document_id"],
                metadata["filename"],
                metadata["file_size"],
                metadata["total_pages"],
                metadata["total_chunks"],
                metadata["status"],
                metadata["created_at"],
            ),
        )

        connection.commit()

    finally:
        connection.close()
