from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.config import get_settings

MODEL_NAME = get_settings().embedding_model_name


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Load the embedding model once and reuse it.
    """

    return SentenceTransformer(
        MODEL_NAME,
        model_kwargs={"dtype": "float32"},
    )


def generate_embedding(text: str) -> list[float]:
    """
    Convert one text into an embedding vector.
    """

    if not text.strip():
        raise ValueError("Text cannot be empty.")

    model = get_embedding_model()

    embedding = model.encode(
        text,
        normalize_embeddings=True,
    )

    return embedding.tolist()


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Convert multiple texts into embedding vectors.
    """

    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError("Texts cannot contain empty values.")

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return embeddings.tolist()
