import numpy as np
import pytest

from app.services import embedding_service


class FakeEmbeddingModel:
    """Fake model for testing without loading a real AI model."""

    def encode(
        self,
        texts,
        batch_size=None,
        normalize_embeddings=False,
        show_progress_bar=None,
    ):
        if isinstance(texts, str):
            return np.array([0.1, 0.2, 0.3], dtype=np.float32)

        return np.array(
            [
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
            ],
            dtype=np.float32,
        )


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeEmbeddingModel()

    monkeypatch.setattr(
        embedding_service,
        "get_embedding_model",
        lambda: model,
    )

    return model


def test_generate_embedding(fake_model):
    embedding = embedding_service.generate_embedding(
        "Artificial Intelligence",
    )

    assert isinstance(embedding, list)
    assert len(embedding) == 3
    assert all(isinstance(value, float) for value in embedding)


def test_generate_embeddings(fake_model):
    embeddings = embedding_service.generate_embeddings(
        ["Artificial Intelligence", "Machine Learning"],
    )

    assert len(embeddings) == 2
    assert all(len(embedding) == 3 for embedding in embeddings)
    assert all(
        isinstance(value, float)
        for embedding in embeddings
        for value in embedding
    )


def test_generate_embedding_rejects_empty_text(fake_model):
    with pytest.raises(ValueError, match="Text cannot be empty"):
        embedding_service.generate_embedding("")


def test_generate_embedding_rejects_whitespace(fake_model):
    with pytest.raises(ValueError, match="Text cannot be empty"):
        embedding_service.generate_embedding("   ")


def test_generate_embeddings_returns_empty_list(fake_model):
    embeddings = embedding_service.generate_embeddings([])

    assert embeddings == []


def test_generate_embeddings_rejects_empty_text(fake_model):
    with pytest.raises(ValueError, match="Texts cannot contain empty values"):
        embedding_service.generate_embeddings(
            ["Artificial Intelligence", ""],
        )


def test_generate_embeddings_rejects_whitespace(fake_model):
    with pytest.raises(ValueError, match="Texts cannot contain empty values"):
        embedding_service.generate_embeddings(
            ["Artificial Intelligence", "   "],
        )
