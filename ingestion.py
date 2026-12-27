"""End-to-end YouTube video ingestion pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from chunking import chunk_transcript
from embeddings import EmbeddingModel
from transcript import fetch_transcript
from vector_store import QdrantVectorStore

ProgressCallback = Callable[[str, float], None]


@dataclass(frozen=True)
class IngestionResult:
    """Summary returned after successfully ingesting a YouTube video."""

    video_id: str
    video_title: str
    video_url: str
    language: Optional[str]
    is_generated: Optional[bool]
    chunk_count: int
    total_duration: float


def ingest_video(
    url_or_id: str,
    embedding_model: EmbeddingModel,
    vector_store: QdrantVectorStore,
    chunk_size_words: int = 180,
    chunk_overlap_words: int = 40,
    preferred_languages: Optional[Sequence[str]] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> IngestionResult:
    """Extract, chunk, embed, and store a YouTube video's transcript in Qdrant."""

    def report(message: str, fraction: float) -> None:
        if progress_callback is not None:
            progress_callback(message, max(0.0, min(1.0, fraction)))

    report("Extracting video information and transcript...", 0.10)
    transcript = fetch_transcript(
        url_or_id=url_or_id,
        preferred_languages=preferred_languages,
    )

    report("Splitting transcript into timestamped chunks...", 0.35)
    chunks = chunk_transcript(
        transcript=transcript,
        chunk_size_words=chunk_size_words,
        chunk_overlap_words=chunk_overlap_words,
    )
    if not chunks:
        raise ValueError("Transcript processing produced no searchable chunks.")

    report(f"Generating embeddings for {len(chunks)} chunks...", 0.60)
    embeddings = embedding_model.embed_texts([chunk.text for chunk in chunks])

    report("Storing embeddings and timestamp metadata in Qdrant...", 0.85)
    # Upsert before deleting stale chunks so a failed write never wipes existing data.
    stored_count = vector_store.upsert_chunks(chunks=chunks, embeddings=embeddings)
    vector_store.delete_video_chunks(
        transcript.video_id,
        exclude_ids=[chunk.chunk_id for chunk in chunks],
    )
    report("Video processing complete.", 1.0)

    return IngestionResult(
        video_id=transcript.video_id,
        video_title=transcript.title,
        video_url=transcript.url,
        language=transcript.language,
        is_generated=transcript.is_generated,
        chunk_count=stored_count,
        total_duration=transcript.total_duration,
    )
