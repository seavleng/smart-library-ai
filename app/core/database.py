import sqlite3

from app.core.config import get_settings

DATABASE_PATH = get_settings().database_path
DATABASE_DIR = DATABASE_PATH.parent


def get_database_connection():
    """
    Create and return a SQLite database connection.
    """

    DATABASE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    """
    Create the documents metadata table if it does not exist.
    """

    connection = get_database_connection()

    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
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

    finally:
        connection.close()
