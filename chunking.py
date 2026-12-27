"""Transcript chunking with overlap and exact timestamp preservation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import List

from transcript import TranscriptSegment, VideoTranscript

# Fixed namespace for deterministic UUID generation per chunk.
CHUNK_UUID_NAMESPACE = uuid.UUID("7f3f3d32-8f64-4d8d-9b34-6b2f6c2e1f10")


@dataclass(frozen=True)
class TranscriptChunk:
    """A semantically coherent, timestamped transcript chunk ready for embedding."""

    chunk_id: str
    chunk_index: int
    video_id: str
    video_title: str
    text: str
    start: float
    end: float

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def _make_chunk_id(
    video_id: str, chunk_index: int, start: float, end: float, text: str
) -> str:
    """Generate a deterministic UUID string for a chunk."""
    key = f"{video_id}:{chunk_index}:{start:.3f}:{end:.3f}:{text}"
    return str(uuid.uuid5(CHUNK_UUID_NAMESPACE, key))


def _ends_with_sentence_boundary(text: str) -> bool:
    stripped = text.rstrip("\"' )]")
    return stripped.endswith((".", "!", "?"))


def _split_oversized_segment(
    segment: TranscriptSegment, max_words: int
) -> List[TranscriptSegment]:
    """Split a single segment exceeding max_words while interpolating timestamps."""
    words = segment.text.split()
    if len(words) <= max_words:
        return [segment]

    total_words = len(words)
    duration = max(0.0, segment.duration)
    parts: List[TranscriptSegment] = []

    for start_idx in range(0, total_words, max_words):
        end_idx = min(start_idx + max_words, total_words)
        part_text = " ".join(words[start_idx:end_idx])
        part_start = segment.start + duration * (start_idx / total_words)
        part_end = segment.start + duration * (end_idx / total_words)
        parts.append(
            TranscriptSegment(
                text=part_text,
                start=part_start,
                duration=max(0.0, part_end - part_start),
            )
        )

    return parts


def _compute_overlap_segments(
    buffer: List[TranscriptSegment], overlap_words: int
) -> List[TranscriptSegment]:
    """Keep trailing segments covering approximately overlap_words for context continuity."""
    if overlap_words <= 0 or not buffer:
        return []

    retained: List[TranscriptSegment] = []
    word_total = 0

    for segment in reversed(buffer):
        seg_words = len(segment.text.split())
        # Never carry over the entire buffer; guarantee forward progress.
        if len(retained) + 1 >= len(buffer):
            break
        retained.insert(0, segment)
        word_total += seg_words
        if word_total >= overlap_words:
            break

    return retained


def chunk_transcript(
    transcript: VideoTranscript,
    chunk_size_words: int = 180,
    chunk_overlap_words: int = 40,
) -> List[TranscriptChunk]:
    """Group cleaned transcript segments into overlapping chunks with start/end timestamps."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be greater than 0.")
    if chunk_overlap_words < 0:
        raise ValueError("chunk_overlap_words cannot be negative.")
    if chunk_overlap_words >= chunk_size_words:
        raise ValueError("chunk_overlap_words must be smaller than chunk_size_words.")

    if not transcript.segments:
        return []

    # Normalize any unusually long single caption entry before windowing.
    normalized_segments: List[TranscriptSegment] = []
    for segment in transcript.segments:
        if not segment.text.strip():
            continue
        normalized_segments.extend(
            _split_oversized_segment(segment, max_words=chunk_size_words)
        )

    if not normalized_segments:
        return []

    chunks: List[TranscriptChunk] = []
    buffer: List[TranscriptSegment] = []
    buffer_words = 0
    has_new_segment = False
    # Allow flushing early at a sentence boundary once the chunk is mostly full.
    soft_boundary_threshold = max(1, int(chunk_size_words * 0.75))

    def flush_chunk(keep_overlap: bool) -> None:
        nonlocal buffer, buffer_words, has_new_segment
        text = " ".join(seg.text.strip() for seg in buffer if seg.text.strip())
        if text:
            start_ts = round(buffer[0].start, 3)
            end_ts = round(max(start_ts, max(seg.end for seg in buffer)), 3)
            chunk_idx = len(chunks)
            chunks.append(
                TranscriptChunk(
                    chunk_id=_make_chunk_id(
                        transcript.video_id, chunk_idx, start_ts, end_ts, text
                    ),
                    chunk_index=chunk_idx,
                    video_id=transcript.video_id,
                    video_title=transcript.title,
                    text=text,
                    start=start_ts,
                    end=end_ts,
                )
            )
        buffer = (
            _compute_overlap_segments(buffer, chunk_overlap_words)
            if keep_overlap
            else []
        )
        buffer_words = sum(len(s.text.split()) for s in buffer)
        has_new_segment = False

    for segment in normalized_segments:
        seg_words = len(segment.text.split())

        if buffer and buffer_words + seg_words > chunk_size_words:
            flush_chunk(keep_overlap=True)

        buffer.append(segment)
        buffer_words += seg_words
        has_new_segment = True

        if buffer_words >= soft_boundary_threshold and _ends_with_sentence_boundary(
            segment.text
        ):
            flush_chunk(keep_overlap=True)

    # Skip trailing buffers made solely of overlap carried over from the last chunk.
    if buffer and has_new_segment:
        flush_chunk(keep_overlap=False)

    return chunks
