from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_path: Path = PROJECT_ROOT / "data" / "metadata.db"
    chroma_path: Path = PROJECT_ROOT / "data" / "chroma"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"

    embedding_model_name: str = (
        "ibm-granite/granite-embedding-97m-multilingual-r2"
    )
    llm_model_name: str = "qwen3:1.7b"

    max_file_size: int = Field(
        default=50 * 1024 * 1024,
        gt=0,
    )
    rag_max_distance: float = Field(
        default=0.25,
        ge=0.0,
        le=2.0,
    )

    @model_validator(mode="after")
    def resolve_storage_paths(self):
        path_fields = (
            "database_path",
            "chroma_path",
            "upload_dir",
        )

        for field_name in path_fields:
            path = getattr(self, field_name)

            if not path.is_absolute():
                setattr(self, field_name, PROJECT_ROOT / path)

            setattr(self, field_name, getattr(self, field_name).resolve())

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
