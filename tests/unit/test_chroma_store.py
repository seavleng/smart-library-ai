import pytest

from app.vectorstore import chroma_store


@pytest.fixture
def test_collection(tmp_path, monkeypatch):
    """Create an isolated ChromaDB collection for each test."""

    test_chroma_path = tmp_path / "test_chroma"

    monkeypatch.setattr(
        chroma_store,
        "CHROMA_PATH",
        test_chroma_path,
    )

    chroma_store.get_chroma_collection.cache_clear()

    collection = chroma_store.get_chroma_collection()

    yield collection

    chroma_store.get_chroma_collection.cache_clear()


@pytest.fixture
def sample_chunks():
    return [
        {
            "chunk_id": 1,
            "page_number": 1,
            "text": "Artificial Intelligence is a field of computer science.",
        },
        {
            "chunk_id": 2,
            "page_number": 2,
            "text": "Machine Learning is a subset of Artificial Intelligence.",
        },
    ]


@pytest.fixture
def sample_embeddings():
    return [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]


def test_add_chunks(test_collection, sample_chunks, sample_embeddings):
    count = chroma_store.add_chunks(
        collection_id="collection-a",
        document_id="doc-001",
        chunks=sample_chunks,
        embeddings=sample_embeddings,
    )

    assert count == 2
    assert test_collection.count() == 2


def test_add_chunks_rejects_mismatched_embeddings(
    test_collection,
    sample_chunks,
):
    with pytest.raises(
        ValueError,
        match="number of chunks and embeddings must match",
    ):
        chroma_store.add_chunks(
            collection_id="collection-a",
            document_id="doc-001",
            chunks=sample_chunks,
            embeddings=[[1.0, 0.0, 0.0]],
        )


def test_add_chunks_returns_zero_for_empty_chunks(test_collection):
    count = chroma_store.add_chunks(
        collection_id="collection-a",
        document_id="doc-001",
        chunks=[],
        embeddings=[],
    )

    assert count == 0
    assert test_collection.count() == 0


def test_search_chunks_returns_relevant_results(
    test_collection,
    sample_chunks,
    sample_embeddings,
):
    chroma_store.add_chunks(
        collection_id="collection-a",
        document_id="doc-001",
        chunks=sample_chunks,
        embeddings=sample_embeddings,
    )

    results = chroma_store.search_chunks(
        query_embedding=[1.0, 0.0, 0.0],
        collection_id="collection-a",
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["text"] == sample_chunks[0]["text"]
    assert results[0]["metadata"]["page_number"] == 1
    assert results[0]["distance"] <= results[1]["distance"]


def test_search_chunks_filters_by_document(
    test_collection,
    sample_chunks,
    sample_embeddings,
):
    chroma_store.add_chunks(
        collection_id="collection-a",
        document_id="doc-001",
        chunks=sample_chunks,
        embeddings=sample_embeddings,
    )

    chroma_store.add_chunks(
        collection_id="collection-a",
        document_id="doc-002",
        chunks=[
            {
                "chunk_id": 1,
                "page_number": 1,
                "text": "Python is a programming language.",
            }
        ],
        embeddings=[[0.0, 0.0, 1.0]],
    )

    results = chroma_store.search_chunks(
        query_embedding=[1.0, 0.0, 0.0],
        collection_id="collection-a",
        document_id="doc-002",
    )

    assert len(results) == 1
    assert results[0]["metadata"]["document_id"] == "doc-002"



@pytest.mark.parametrize(
    "document_id",
    ["", "   "],
)
def test_search_chunks_rejects_empty_document_id(
    test_collection,
    document_id,
):
    with pytest.raises(
        ValueError,
        match="Document ID cannot be empty",
    ):
        chroma_store.search_chunks(
            query_embedding=[1.0, 0.0, 0.0],
            collection_id="collection-a",
            document_id=document_id,
        )

def test_search_chunks_rejects_invalid_top_k(test_collection):
    with pytest.raises(
        ValueError,
        match="top_k must be greater than 0",
    ):
        chroma_store.search_chunks(
            query_embedding=[1.0, 0.0, 0.0],
            collection_id="collection-a",
            top_k=0,
        )


def test_list_documents(
    test_collection,
    sample_chunks,
    sample_embeddings,
):
    chroma_store.add_chunks(
        collection_id="collection-a",
        document_id="doc-001",
        chunks=sample_chunks,
        embeddings=sample_embeddings,
    )

    documents = chroma_store.list_documents()

    assert len(documents) == 1
    assert documents[0]["collection_id"] == "collection-a"
    assert documents[0]["document_id"] == "doc-001"
    assert documents[0]["total_chunks"] == 2
    assert documents[0]["total_pages"] == 2


def test_delete_document(
    test_collection,
    sample_chunks,
    sample_embeddings,
):
    chroma_store.add_chunks(
        collection_id="collection-a",
        document_id="doc-001",
        chunks=sample_chunks,
        embeddings=sample_embeddings,
    )

    chroma_store.delete_document(
        collection_id="collection-a",
        document_id="doc-001",
    )

    assert test_collection.count() == 0


def test_restore_document_chunks(
    test_collection,
    sample_chunks,
    sample_embeddings,
):
    chroma_store.add_chunks(
        collection_id="collection-a",
        document_id="doc-001",
        chunks=sample_chunks,
        embeddings=sample_embeddings,
    )

    previous_records = test_collection.get(
        where={
            "$and": [
                {"collection_id": "collection-a"},
                {"document_id": "doc-001"},
            ]
        },
        include=[
            "documents",
            "embeddings",
            "metadatas",
        ],
    )

    # Simulate an update that changes the document's chunks.
    chroma_store.add_chunks(
        collection_id="collection-a",
        document_id="doc-001",
        chunks=[
            {
                "chunk_id": 1,
                "page_number": 1,
                "text": "Updated document content.",
            }
        ],
        embeddings=[[0.0, 0.0, 1.0]],
    )

    chroma_store.restore_document_chunks(
        collection_id="collection-a",
        document_id="doc-001",
        previous_records=previous_records,
    )

    restored_records = test_collection.get(
        include=[
            "documents",
            "embeddings",
            "metadatas",
        ],
    )

    assert set(restored_records["ids"]) == set(previous_records["ids"])
    assert set(restored_records["documents"]) == set(previous_records["documents"])
    assert test_collection.count() == 2
