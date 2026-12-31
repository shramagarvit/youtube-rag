"""Sentence Transformers embedding generation wrapper."""

from __future__ import annotations

from typing import List, Sequence


class EmbeddingError(Exception):
    """Raised when loading the embedding model or generating embeddings fails."""


class EmbeddingModel:
    """Lazy-loaded Sentence Transformers encoder producing unit-normalized vectors."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            return self._model
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed. "
                "Run `pip install -r requirements.txt` to install dependencies."
            ) from exc
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load embedding model '{self.model_name}': {exc}"
            ) from exc

    def _with_prefix(self, texts: Sequence[str], kind: str) -> List[str]:
        if "e5" not in self.model_name.lower():
            return list(texts)
        prefix = f"{kind}: "
        return [text if text.startswith(prefix) else f"{prefix}{text}" for text in texts]

    def _encode(self, texts: Sequence[str], batch_size: int) -> List[List[float]]:
        model = self._load()
        try:
            # L2 normalization aligns dot product with cosine similarity.
            vectors = model.encode(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return vectors.astype("float32").tolist()
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

    def embed_texts(
        self, texts: Sequence[str], batch_size: int = 32
    ) -> List[List[float]]:
        """Generate normalized dense embedding vectors for stored passage texts."""
        cleaned = [str(text).strip() for text in texts]
        if not cleaned:
            return []
        if any(not t for t in cleaned):
            raise EmbeddingError("Cannot generate embeddings for empty text entries.")
        return self._encode(self._with_prefix(cleaned, "passage"), batch_size=batch_size)

    def embed_query(self, query: str) -> List[float]:
        """Generate a normalized embedding vector for a single search query."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingError("Query text cannot be empty.")
        return self._encode(self._with_prefix([cleaned], "query"), batch_size=1)[0]
