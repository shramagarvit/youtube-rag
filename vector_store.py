"""Qdrant vector database wrapper configured with cosine similarity and HNSW indexing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from qdrant_client import QdrantClient, models

from chunking import TranscriptChunk
from transcript import build_timestamp_url


class VectorStoreError(Exception):
    """Base exception for Qdrant vector store operations."""


class VectorStoreConnectionError(VectorStoreError):
    """Raised when connecting to or communicating with Qdrant fails."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A transcript chunk returned from semantic similarity search."""

    score: float
    video_id: str
    video_title: str
    text: str
    start: float
    end: float
    chunk_index: int
    timestamp_url: str


def _video_filter(
    video_id: str, exclude_ids: Optional[Sequence[str]] = None
) -> models.Filter:
    """Build a Qdrant filter matching video_id, optionally excluding given point IDs."""
    must = [
        models.FieldCondition(
            key="video_id",
            match=models.MatchValue(value=video_id),
        )
    ]
    must_not = (
        [models.HasIdCondition(has_id=list(exclude_ids))] if exclude_ids else None
    )
    return models.Filter(must=must, must_not=must_not)


def _extract_vector_size(collection_info) -> Optional[int]:
    """Read the vector dimension from a Qdrant collection info object."""
    try:
        vectors_cfg = collection_info.config.params.vectors
        if hasattr(vectors_cfg, "size") and vectors_cfg.size is not None:
            return int(vectors_cfg.size)
        if isinstance(vectors_cfg, dict) and vectors_cfg:
            first = next(iter(vectors_cfg.values()))
            if hasattr(first, "size"):
                return int(first.size)
    except Exception:
        return None
    return None


class QdrantVectorStore:
    """Manages Qdrant collection lifecycle, HNSW indexing, upserts, and Top-K search."""

    def __init__(
        self,
        collection_name: str = "youtube_transcripts_v2",
        mode: str = "auto",
        url: str = "",
        api_key: str = "",
        path: str = "qdrant_data",
        timeout: float = 10.0,
        hnsw_m: int = 16,
        hnsw_ef_construct: int = 100,
        hnsw_search_ef: int = 64,
    ) -> None:
        self.collection_name = collection_name
        self.url = url.strip()
        self.api_key = api_key.strip()
        self.path = path if path == ":memory:" else str(Path(path).resolve())
        self.timeout = timeout
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construct = hnsw_ef_construct
        self.hnsw_search_ef = hnsw_search_ef

        resolved_mode = mode.strip().lower()
        if resolved_mode not in {"server", "local"}:
            resolved_mode = "server" if self.url else "local"
        self.mode = resolved_mode

        self._client: Optional[QdrantClient] = None

    def _get_client(self) -> QdrantClient:
        if self._client is not None:
            return self._client

        try:
            if self.mode == "server":
                if not self.url:
                    raise VectorStoreConnectionError(
                        "QDRANT_MODE is set to 'server', but QDRANT_URL is empty."
                    )
                self._client = QdrantClient(
                    url=self.url,
                    api_key=self.api_key or None,
                    timeout=self.timeout,
                )
            else:
                if self.path != ":memory:":
                    Path(self.path).mkdir(parents=True, exist_ok=True)
                self._client = QdrantClient(path=self.path)
            return self._client
        except VectorStoreConnectionError:
            raise
        except Exception as exc:
            target = self.url if self.mode == "server" else self.path
            raise VectorStoreConnectionError(
                f"Could not initialize Qdrant ({self.mode} mode at '{target}'): {exc}"
            ) from exc

    def collection_exists(self) -> bool:
        """Check whether the configured collection already exists in Qdrant."""
        client = self._get_client()
        try:
            return bool(client.collection_exists(self.collection_name))
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Failed to check Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

    def ensure_collection(self, vector_size: int) -> bool:
        """Create the collection if missing using Cosine distance and HNSW indexing.

        Never deletes or recreates an existing collection.
        Returns True if the collection was newly created, False if it already existed.
        """
        if vector_size <= 0:
            raise VectorStoreError(f"Invalid vector size: {vector_size}")

        client = self._get_client()
        if self.collection_exists():
            try:
                info = client.get_collection(self.collection_name)
                existing_dim = _extract_vector_size(info)
                if existing_dim is not None and existing_dim != vector_size:
                    raise VectorStoreError(
                        f"Existing Qdrant collection '{self.collection_name}' uses vector "
                        f"dimension {existing_dim}, but the embedding model produces "
                        f"{vector_size}-dimensional vectors. Change QDRANT_COLLECTION or "
                        "switch back to the original embedding model."
                    )
                return False
            except VectorStoreError:
                raise
            except Exception as exc:
                raise VectorStoreConnectionError(
                    f"Failed to inspect collection '{self.collection_name}': {exc}"
                ) from exc

        try:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
                # Configure HNSW parameters explicitly for approximate nearest-neighbor search.
                hnsw_config=models.HnswConfigDiff(
                    m=self.hnsw_m,
                    ef_construct=self.hnsw_ef_construct,
                ),
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to create Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

        # Create a keyword payload index on video_id when supported (server mode).
        if self.mode == "server":
            try:
                client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="video_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass

        return True

    def delete_video_chunks(
        self, video_id: str, exclude_ids: Optional[Sequence[str]] = None
    ) -> None:
        """Delete points for one video_id (optionally keeping exclude_ids)."""
        if not self.collection_exists():
            return
        client = self._get_client()
        try:
            client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=_video_filter(video_id, exclude_ids=exclude_ids)
                ),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to remove previous chunks for video '{video_id}': {exc}"
            ) from exc

    def upsert_chunks(
        self,
        chunks: Sequence[TranscriptChunk],
        embeddings: Sequence[Sequence[float]],
        batch_size: int = 128,
    ) -> int:
        """Store transcript chunks and their vectors as points in Qdrant."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Mismatch between chunk count ({len(chunks)}) and embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        vector_size = len(embeddings[0])
        self.ensure_collection(vector_size=vector_size)

        points: List[models.PointStruct] = []
        for chunk, vector in zip(chunks, embeddings):
            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector=list(vector),
                    payload={
                        "video_id": chunk.video_id,
                        "video_title": chunk.video_title,
                        "text": chunk.text,
                        "start": float(chunk.start),
                        "end": float(chunk.end),
                        "chunk_index": int(chunk.chunk_index),
                    },
                )
            )

        client = self._get_client()
        try:
            for idx in range(0, len(points), batch_size):
                client.upsert(
                    collection_name=self.collection_name,
                    points=points[idx : idx + batch_size],
                    wait=True,
                )
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Failed to store transcript chunks in Qdrant: {exc}"
            ) from exc

        return len(points)

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        video_id: Optional[str] = None,
        score_threshold: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        """Run Top-K cosine similarity search with HNSW parameters and optional video filter."""
        if top_k <= 0:
            raise VectorStoreError("top_k must be greater than 0.")
        if not self.collection_exists():
            return []

        query_filter = _video_filter(video_id) if video_id else None

        # HNSW search_params applies to server-mode ANN search; local mode uses exact search.
        search_params = (
            models.SearchParams(hnsw_ef=self.hnsw_search_ef)
            if self.mode == "server"
            else None
        )
        client = self._get_client()

        try:
            query_kwargs = {
                "collection_name": self.collection_name,
                "query": list(query_embedding),
                "query_filter": query_filter,
                "limit": top_k,
                "score_threshold": score_threshold,
                "with_payload": True,
            }
            if search_params is not None:
                query_kwargs["search_params"] = search_params
            hits = client.query_points(**query_kwargs).points
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Qdrant similarity search failed: {exc}"
            ) from exc

        results: List[RetrievedChunk] = []
        for hit in hits:
            payload = hit.payload or {}
            vid = str(payload.get("video_id", ""))
            start_ts = float(payload.get("start", 0.0))
            end_ts = float(payload.get("end", start_ts))
            results.append(
                RetrievedChunk(
                    score=float(hit.score),
                    video_id=vid,
                    video_title=str(payload.get("video_title", f"YouTube Video ({vid})")),
                    text=str(payload.get("text", "")),
                    start=start_ts,
                    end=end_ts,
                    chunk_index=int(payload.get("chunk_index", 0)),
                    timestamp_url=build_timestamp_url(vid, start_ts),
                )
            )

        return results

    def list_indexed_videos(self) -> List[Dict[str, object]]:
        """Return unique indexed videos and their chunk counts from the collection."""
        # shortcut: full collection scroll; maintain a metadata index or cache when collections grow large.
        if not self.collection_exists():
            return []

        client = self._get_client()
        videos: Dict[str, Dict[str, object]] = {}
        offset = None

        try:
            while True:
                records, offset = client.scroll(
                    collection_name=self.collection_name,
                    limit=256,
                    offset=offset,
                    with_payload=["video_id", "video_title"],
                    with_vectors=False,
                )
                for record in records:
                    payload = record.payload or {}
                    vid = str(payload.get("video_id", "")).strip()
                    if not vid:
                        continue
                    title = str(
                        payload.get("video_title", f"YouTube Video ({vid})")
                    ).strip()
                    if vid not in videos:
                        videos[vid] = {
                            "video_id": vid,
                            "video_title": title,
                            "chunk_count": 0,
                        }
                    videos[vid]["chunk_count"] = int(videos[vid]["chunk_count"]) + 1
                if offset is None:
                    break
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Failed to list indexed videos from Qdrant: {exc}"
            ) from exc

        return sorted(
            videos.values(),
            key=lambda item: str(item["video_title"]).lower(),
        )

    def get_video_chunks(self, video_id: str) -> List[RetrievedChunk]:
        """Return all stored chunks for one video ordered by chunk_index."""
        if not self.collection_exists():
            return []

        client = self._get_client()
        video_filter = _video_filter(video_id)
        chunks: List[RetrievedChunk] = []
        offset = None

        try:
            while True:
                records, offset = client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=video_filter,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for record in records:
                    payload = record.payload or {}
                    vid = str(payload.get("video_id", video_id))
                    start_ts = float(payload.get("start", 0.0))
                    end_ts = float(payload.get("end", start_ts))
                    chunks.append(
                        RetrievedChunk(
                            score=1.0,
                            video_id=vid,
                            video_title=str(
                                payload.get("video_title", f"YouTube Video ({vid})")
                            ),
                            text=str(payload.get("text", "")),
                            start=start_ts,
                            end=end_ts,
                            chunk_index=int(payload.get("chunk_index", 0)),
                            timestamp_url=build_timestamp_url(vid, start_ts),
                        )
                    )
                if offset is None:
                    break
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Failed to load chunks for video '{video_id}' from Qdrant: {exc}"
            ) from exc

        return sorted(chunks, key=lambda c: c.chunk_index)
