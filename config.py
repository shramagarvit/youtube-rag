"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# Load .env from the project directory without overriding explicit env vars.
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def _get_str(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float for {name}: {raw!r}") from exc


def _get_list(name: str, default: List[str]) -> List[str]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()] or list(default)


def _resolve_qdrant_path(raw_path: str) -> str:
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate
    return str(candidate.resolve())


@dataclass(frozen=True)
class Settings:
    """Typed runtime settings for the YouTube Timestamp-Based RAG app."""

    # Gemini LLM configuration
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    # Sentence Transformers embedding model configuration
    embedding_model: str = "intfloat/multilingual-e5-small"

    # Qdrant configuration
    # Supported modes: "auto" (server if QDRANT_URL is set, else local disk), "server", "local"
    qdrant_mode: str = "auto"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_path: str = str((BASE_DIR / "qdrant_data").resolve())
    qdrant_collection: str = "youtube_transcripts_v2"
    qdrant_timeout: float = 10.0

    # SQLite revision storage
    sqlite_path: str = str((BASE_DIR / "revision.db").resolve())

    # HNSW index parameters
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100
    hnsw_search_ef: int = 64

    # Transcript extraction & chunking configuration
    transcript_languages: List[str] = field(
        default_factory=lambda: ["en", "en-US", "en-GB"]
    )
    chunk_size_words: int = 180
    chunk_overlap_words: int = 40

    # Retrieval configuration
    top_k: int = 5
    min_similarity_score: float = 0.75


def get_settings() -> Settings:
    """Build a Settings instance from the current environment variables."""
    return Settings(
        gemini_api_key=_get_str("GEMINI_API_KEY"),
        gemini_model=_get_str("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        embedding_model=_get_str("EMBEDDING_MODEL", "intfloat/multilingual-e5-small"),
        qdrant_mode=_get_str("QDRANT_MODE", "auto"),
        qdrant_url=_get_str("QDRANT_URL"),
        qdrant_api_key=_get_str("QDRANT_API_KEY"),
        qdrant_path=_resolve_qdrant_path(_get_str("QDRANT_PATH", "qdrant_data")),
        qdrant_collection=_get_str("QDRANT_COLLECTION", "youtube_transcripts_v2"),
        qdrant_timeout=_get_float("QDRANT_TIMEOUT", 10.0),
        sqlite_path=_resolve_qdrant_path(_get_str("SQLITE_PATH", "revision.db")),
        hnsw_m=_get_int("QDRANT_HNSW_M", 16),
        hnsw_ef_construct=_get_int("QDRANT_HNSW_EF_CONSTRUCT", 100),
        hnsw_search_ef=_get_int("QDRANT_HNSW_SEARCH_EF", 64),
        transcript_languages=_get_list("TRANSCRIPT_LANGUAGES", ["en", "en-US", "en-GB"]),
        chunk_size_words=_get_int("CHUNK_SIZE_WORDS", 180),
        chunk_overlap_words=_get_int("CHUNK_OVERLAP_WORDS", 40),
        top_k=_get_int("TOP_K", 5),
        min_similarity_score=_get_float("MIN_SIMILARITY_SCORE", 0.75),
    )
