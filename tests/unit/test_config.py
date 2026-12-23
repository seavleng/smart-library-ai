from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import PROJECT_ROOT, Settings


def test_default_settings():
    settings = Settings(_env_file=None)

    assert settings.database_path == PROJECT_ROOT / "data" / "metadata.db"
    assert settings.chroma_path == PROJECT_ROOT / "data" / "chroma"
    assert settings.upload_dir == PROJECT_ROOT / "data" / "uploads"
    assert settings.max_file_size == 50 * 1024 * 1024
    assert settings.rag_max_distance == 0.25


@pytest.mark.parametrize("value", [0, -1])
def test_max_file_size_must_be_positive(value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_file_size=value)


@pytest.mark.parametrize("value", [-0.01, 2.01])
def test_rag_max_distance_must_be_between_zero_and_two(value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rag_max_distance=value)


@pytest.mark.parametrize("value", [0.0, 0.20, 2.0])
def test_valid_rag_max_distance(value):
    settings = Settings(_env_file=None, rag_max_distance=value)

    assert settings.rag_max_distance == value


def test_relative_storage_paths_are_resolved():
    settings = Settings(
        _env_file=None,
        database_path=Path("custom/database.db"),
        chroma_path=Path("custom/chroma"),
        upload_dir=Path("custom/uploads"),
    )

    assert settings.database_path == (
        PROJECT_ROOT / "custom" / "database.db"
    ).resolve()
    assert settings.chroma_path == (
        PROJECT_ROOT / "custom" / "chroma"
    ).resolve()
    assert settings.upload_dir == (
        PROJECT_ROOT / "custom" / "uploads"
    ).resolve()



def test_absolute_storage_paths_are_preserved(tmp_path):
    database_path = tmp_path / "custom.db"
    chroma_path = tmp_path / "chroma"
    upload_dir = tmp_path / "uploads"

    settings = Settings(
        _env_file=None,
        database_path=database_path,
        chroma_path=chroma_path,
        upload_dir=upload_dir,
    )

    assert settings.database_path == database_path.resolve()
    assert settings.chroma_path == chroma_path.resolve()
    assert settings.upload_dir == upload_dir.resolve()


def test_get_settings_returns_cached_instance():
    from app.core.config import get_settings

    get_settings.cache_clear()

    try:
        first = get_settings()
        second = get_settings()

        assert first is second

    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("value", [1, 1024, 50 * 1024 * 1024])
def test_valid_max_file_size(value):
    settings = Settings(_env_file=None, max_file_size=value)

    assert settings.max_file_size == value
