from functools import lru_cache

import chromadb

from app.core.config import get_settings

CHROMA_PATH = get_settings().chroma_path

COLLECTION_NAME = "smart_library_chunks"


@lru_cache(maxsize=1)
def get_chroma_collection():
    """
    Create or reuse a persistent ChromaDB collection.
    """

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    return collection


def add_chunks(
    collection_id: str,
    document_id: str,
    chunks: list[dict],
    embeddings: list[list[float]],
) -> int:
    """
    Store text chunks and their embeddings in ChromaDB.
    """

    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks and embeddings must match."
        )

    if not chunks:
        return 0

    collection = get_chroma_collection()

    ids = [
        f"{collection_id}:{document_id}:{chunk['chunk_id']}"
        for chunk in chunks
    ]

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    metadatas = [
        {
            "collection_id": collection_id,
            "document_id": document_id,
            "chunk_id": chunk["chunk_id"],
            "page_number": chunk["page_number"],
        }
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return len(chunks)


def search_chunks(
    query_embedding: list[float],
    collection_id: str,
    document_id: str | None = None,
    top_k: int = 5,
) -> list[dict]:
    """
    Search for the most relevant text chunks.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    if document_id is not None and not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    collection = get_chroma_collection()

    where = {
        "collection_id": collection_id,
    }

    if document_id:
        where = {
            "$and": [
                {"collection_id": collection_id},
                {"document_id": document_id},
            ]
        }

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    matches = []

    for index in range(len(results["ids"][0])):
        matches.append({
            "id": results["ids"][0][index],
            "text": results["documents"][0][index],
            "metadata": results["metadatas"][0][index],
            "distance": results["distances"][0][index],
        })

    return matches


def list_documents(
    collection_id: str | None = None,
) -> list[dict]:
    """
    List documents stored in ChromaDB.

    Group chunks by collection_id and document_id.
    """

    collection = get_chroma_collection()

    where = None

    if collection_id:
        where = {
            "collection_id": collection_id,
        }

    results = collection.get(
        where=where,
        include=["metadatas"],
    )

    documents = {}

    for metadata in results["metadatas"]:
        key = (
            metadata["collection_id"],
            metadata["document_id"],
        )

        if key not in documents:
            documents[key] = {
                "collection_id": metadata["collection_id"],
                "document_id": metadata["document_id"],
                "total_chunks": 0,
                "pages": set(),
            }

        documents[key]["total_chunks"] += 1

        documents[key]["pages"].add(
            metadata["page_number"]
        )

    document_list = []

    for document in documents.values():
        document_list.append({
            "collection_id": document["collection_id"],
            "document_id": document["document_id"],
            "total_chunks": document["total_chunks"],
            "total_pages": len(document["pages"]),
        })

    return sorted(
        document_list,
        key=lambda item: (
            item["collection_id"],
            item["document_id"],
        ),
    )


def delete_document(
    collection_id: str,
    document_id: str,
) -> None:
    """
    Delete all chunks belonging to a document.
    """

    collection = get_chroma_collection()

    collection.delete(
        where={
            "$and": [
                {"collection_id": collection_id},
                {"document_id": document_id},
            ]
        }
    )


def restore_document_chunks(
    collection_id: str,
    document_id: str,
    previous_records: dict,
) -> None:
    """
    Restore a document's previous ChromaDB records safely.

    Restore previous records before deleting records that
    were not part of the original backup.
    """

    collection = get_chroma_collection()

    previous_ids = previous_records["ids"]
    previous_documents = previous_records["documents"]
    previous_embeddings = previous_records["embeddings"]
    previous_metadatas = previous_records["metadatas"]

    record_lengths = [
        len(previous_ids),
        len(previous_documents),
        len(previous_embeddings),
        len(previous_metadatas),
    ]

    if len(set(record_lengths)) != 1:
        raise ValueError(
            "Previous ChromaDB records contain inconsistent data."
        )

    # Step 1: Restore previous records before deleting anything.
    if previous_ids:
        collection.upsert(
            ids=previous_ids,
            documents=previous_documents,
            embeddings=previous_embeddings,
            metadatas=previous_metadatas,
        )

    # Step 2: Find current records that were not in the backup.
    current_records = collection.get(
        where={
            "$and": [
                {"collection_id": collection_id},
                {"document_id": document_id},
            ]
        },
        include=[],
    )

    previous_id_set = set(previous_ids)

    stale_ids = [
        record_id
        for record_id in current_records["ids"]
        if record_id not in previous_id_set
    ]

    # Step 3: Delete only records that were not in the backup.
    if stale_ids:
        collection.delete(ids=stale_ids)
