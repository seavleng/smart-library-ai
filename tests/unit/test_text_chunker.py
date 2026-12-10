import pytest

from app.services.text_chunker import (
    split_into_sentences,
    chunk_text,
    chunk_pages,
)


def test_split_into_sentences():
    text = "First sentence. Second sentence! Third sentence?"

    sentences = split_into_sentences(text)

    assert sentences == [
        "First sentence.",
        "Second sentence!",
        "Third sentence?",
    ]


def test_chunk_empty_text():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_chunk_text_respects_chunk_size():
    text = (
        "Alpha sentence. "
        "Bravo sentence. "
        "Charlie sentence."
    )

    chunks = chunk_text(
        text,
        chunk_size=35,
        chunk_overlap=0,
    )

    assert len(chunks) == 2
    assert all(len(chunk) <= 35 for chunk in chunks)


def test_chunk_text_preserves_complete_sentences():
    text = "First sentence. Second sentence. Third sentence."

    chunks = chunk_text(
        text,
        chunk_size=35,
        chunk_overlap=0,
    )

    combined_text = " ".join(chunks)

    assert "First sentence." in combined_text
    assert "Second sentence." in combined_text
    assert "Third sentence." in combined_text


def test_chunk_text_creates_sentence_overlap():
    text = (
        "Alpha sentence. "
        "Bravo sentence. "
        "Charlie sentence."
    )

    chunks = chunk_text(
        text,
        chunk_size=40,
        chunk_overlap=18,
    )

    assert len(chunks) == 2
    assert "Bravo sentence." in chunks[0]
    assert "Bravo sentence." in chunks[1]


def test_chunk_text_keeps_long_sentence():
    text = "A" * 60 + "."

    chunks = chunk_text(
        text,
        chunk_size=30,
        chunk_overlap=5,
    )

    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("Some text.", chunk_size=0)

    with pytest.raises(ValueError):
        chunk_text("Some text.", chunk_overlap=-1)

    with pytest.raises(ValueError):
        chunk_text(
            "Some text.",
            chunk_size=100,
            chunk_overlap=100,
        )


def test_chunk_pages_preserves_page_numbers():
    pages = [
        {
            "page_number": 1,
            "text": "First page content.",
        },
        {
            "page_number": 2,
            "text": "Second page content.",
        },
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) == 2
    assert chunks[0]["page_number"] == 1
    assert chunks[1]["page_number"] == 2


def test_chunk_pages_generates_unique_ids():
    pages = [
        {
            "page_number": 1,
            "text": "First page content.",
        },
        {
            "page_number": 2,
            "text": "Second page content.",
        },
    ]

    chunks = chunk_pages(pages)

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))
    assert chunk_ids == [1, 2]
