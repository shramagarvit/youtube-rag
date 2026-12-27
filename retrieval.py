"""Semantic Top-K retrieval pipeline backed by Sentence Transformers and Qdrant."""

from __future__ import annotations

from typing import List, Optional

from embeddings import EmbeddingModel
from vector_store import QdrantVectorStore, RetrievedChunk


class RetrievalError(Exception):
    """Raised when retrieval input is invalid or search fails."""


def retrieve_relevant_chunks(
    question: str,
    embedding_model: EmbeddingModel,
    vector_store: QdrantVectorStore,
    top_k: int = 5,
    video_id: Optional[str] = None,
    min_score: Optional[float] = None,
) -> List[RetrievedChunk]:
    """Embed a natural-language question and retrieve Top-K relevant transcript chunks."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise RetrievalError("Please enter a question before searching.")

    if top_k <= 0:
        raise RetrievalError("top_k must be a positive integer.")

    # Use the exact same embedding model used during ingestion.
    query_vector = embedding_model.embed_query(cleaned_question)

    return vector_store.search(
        query_embedding=query_vector,
        top_k=top_k,
        video_id=video_id,
        score_threshold=min_score,
    )
