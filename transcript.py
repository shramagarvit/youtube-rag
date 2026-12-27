"""YouTube URL parsing, metadata lookup, transcript extraction, and timestamp helpers."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence
from urllib.parse import parse_qs, urlparse

import requests
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api import _errors as yt_errors

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_HOST_SUFFIXES = (
    "youtube.com",
    "youtube-nocookie.com",
    "youtu.be",
)
# Matches common closed-caption sound annotations such as [Music], (applause), etc.
NOISE_TAG_PATTERN = re.compile(
    r"[\[\(]\s*(?:music|applause|laughter|cheering|cheers|inaudible|silence|"
    r"sighs?|coughs?|clears throat|snorts?|groans?|gasp|screaming|singing|"
    r"sound effect|background music)\s*[\]\)]",
    re.IGNORECASE,
)
WHITESPACE_PATTERN = re.compile(r"\s+")
MUSIC_GLYPH_PATTERN = re.compile(r"[♪♫]+")


class TranscriptExtractionError(Exception):
    """Raised when a YouTube URL is invalid or its transcript cannot be retrieved."""


@dataclass(frozen=True)
class TranscriptSegment:
    """Single timestamped entry from a YouTube transcript."""

    text: str
    start: float
    duration: float

    @property
    def end(self) -> float:
        return max(self.start, self.start + max(0.0, self.duration))


@dataclass(frozen=True)
class VideoTranscript:
    """Extracted transcript and metadata for one YouTube video."""

    video_id: str
    title: str
    url: str
    segments: List[TranscriptSegment]
    language: Optional[str] = None
    is_generated: Optional[bool] = None

    @property
    def total_duration(self) -> float:
        return max((seg.end for seg in self.segments), default=0.0)


def extract_video_id(url_or_id: str) -> str:
    """Extract and validate an 11-character YouTube video ID from a URL or raw ID."""
    if not url_or_id or not url_or_id.strip():
        raise TranscriptExtractionError("Please enter a valid YouTube video URL.")

    candidate = url_or_id.strip()

    # Allow bare 11-character video IDs directly.
    if VIDEO_ID_PATTERN.match(candidate):
        return candidate

    # Support URLs entered without an explicit scheme (e.g. youtube.com/watch?v=...).
    parse_target = candidate
    if "://" not in parse_target:
        parse_target = f"https://{parse_target}"

    parsed = urlparse(parse_target)
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    is_youtube_host = any(
        host == suffix or host.endswith(f".{suffix}")
        for suffix in YOUTUBE_HOST_SUFFIXES
    )
    if not is_youtube_host:
        raise TranscriptExtractionError(
            f"'{candidate}' is not a valid YouTube URL. "
            "Supported formats include youtube.com/watch?v=..., youtu.be/..., "
            "and youtube.com/shorts/..."
        )

    video_id: Optional[str] = None
    path_parts = [part for part in parsed.path.split("/") if part]

    if host == "youtu.be":
        if path_parts:
            video_id = path_parts[0]
    else:
        query_params = parse_qs(parsed.query)
        if "v" in query_params and query_params["v"]:
            video_id = query_params["v"][0]
        elif len(path_parts) >= 2 and path_parts[0] in {
            "embed",
            "shorts",
            "live",
            "v",
            "e",
        }:
            video_id = path_parts[1]

    if not video_id or not VIDEO_ID_PATTERN.match(video_id):
        raise TranscriptExtractionError(
            "Could not extract a valid 11-character YouTube video ID from the URL."
        )

    return video_id


def build_video_url(video_id: str) -> str:
    """Return the canonical YouTube watch URL for a video ID."""
    return f"https://www.youtube.com/watch?v={video_id}"


def build_timestamp_url(video_id: str, start_seconds: float) -> str:
    """Build a clickable YouTube URL pointing directly to start_seconds."""
    whole_seconds = max(0, int(start_seconds))
    return f"https://www.youtube.com/watch?v={video_id}&t={whole_seconds}s"


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS (or H:MM:SS for videos >= 1 hour)."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def clean_transcript_text(text: str) -> str:
    """Normalize HTML entities, remove caption artifacts, and collapse whitespace."""
    if not text:
        return ""
    cleaned = html.unescape(text)
    cleaned = cleaned.replace("\n", " ").replace("\r", " ").replace("\xa0", " ")
    cleaned = MUSIC_GLYPH_PATTERN.sub(" ", cleaned)
    cleaned = NOISE_TAG_PATTERN.sub(" ", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def fetch_video_title(video_id: str, timeout: float = 8.0) -> str:
    """Retrieve a YouTube video's title via the public oEmbed endpoint."""
    oembed_url = "https://www.youtube.com/oembed"
    try:
        response = requests.get(
            oembed_url,
            params={"url": build_video_url(video_id), "format": "json"},
            timeout=timeout,
        )
        if response.status_code == 200:
            payload = response.json()
            title = str(payload.get("title", "")).strip()
            if title:
                return title
    except (requests.RequestException, ValueError):
        pass
    return f"YouTube Video ({video_id})"


def _normalize_raw_segments(raw_items: Iterable[Any]) -> List[TranscriptSegment]:
    """Convert youtube-transcript-api snippet objects to TranscriptSegment dataclasses."""
    segments: List[TranscriptSegment] = []
    for item in raw_items:
        cleaned = clean_transcript_text(str(item.text))
        if not cleaned:
            continue
        try:
            start = max(0.0, float(item.start))
            duration = max(0.0, float(item.duration))
        except (TypeError, ValueError):
            continue
        segments.append(TranscriptSegment(text=cleaned, start=start, duration=duration))
    return segments


def _select_and_fetch_from_list(
    transcript_list: Any, preferred_languages: Sequence[str]
) -> tuple[Any, Optional[str], Optional[bool]]:
    """Select the best available transcript (manual preferred over auto-generated)."""
    selected = None
    langs = list(preferred_languages)

    if langs:
        for finder in (
            transcript_list.find_manually_created_transcript,
            transcript_list.find_generated_transcript,
        ):
            try:
                selected = finder(langs)
                break
            except yt_errors.NoTranscriptFound:
                continue

    if selected is None:
        available = list(transcript_list)
        if not available:
            raise TranscriptExtractionError("No captions are available for this video.")
        manual = [t for t in available if not t.is_generated]
        selected = manual[0] if manual else available[0]

    fetched = selected.fetch()
    language = getattr(selected, "language_code", None) or getattr(
        selected, "language", None
    )
    return fetched, language, getattr(selected, "is_generated", None)


def _translate_yt_exception(exc: Exception, video_id: str) -> TranscriptExtractionError:
    """Map youtube-transcript-api exceptions into clear application errors."""
    if isinstance(exc, yt_errors.InvalidVideoId):
        return TranscriptExtractionError(f"Invalid YouTube video ID: '{video_id}'.")
    if isinstance(exc, yt_errors.TranscriptsDisabled):
        return TranscriptExtractionError(
            "Captions/transcripts are disabled for this YouTube video."
        )
    if isinstance(exc, yt_errors.NoTranscriptFound):
        return TranscriptExtractionError(
            "No transcript or captions were found for this YouTube video."
        )
    if isinstance(exc, yt_errors.AgeRestricted):
        return TranscriptExtractionError(
            "This video is age-restricted and its transcript cannot be accessed."
        )
    if isinstance(exc, yt_errors.VideoUnavailable):
        return TranscriptExtractionError(
            "This YouTube video is unavailable, private, or removed."
        )
    if isinstance(exc, (yt_errors.IpBlocked, yt_errors.RequestBlocked)):
        return TranscriptExtractionError(
            "YouTube temporarily rate-limited or blocked transcript requests. "
            "Please wait a moment and try again."
        )
    return TranscriptExtractionError(
        f"Failed to retrieve transcript for video '{video_id}': {exc}"
    )


def fetch_transcript(
    url_or_id: str,
    preferred_languages: Optional[Sequence[str]] = None,
    title_timeout: float = 8.0,
) -> VideoTranscript:
    """Extract metadata and cleaned, timestamped transcript segments for a YouTube video."""
    video_id = extract_video_id(url_or_id)
    languages = list(preferred_languages or ["en", "en-US", "en-GB"])

    try:
        transcript_list = YouTubeTranscriptApi().list(video_id)
        fetched, language, is_generated = _select_and_fetch_from_list(
            transcript_list, languages
        )
    except TranscriptExtractionError:
        raise
    except Exception as exc:
        raise _translate_yt_exception(exc, video_id) from exc

    segments = _normalize_raw_segments(fetched)
    if not segments:
        raise TranscriptExtractionError(
            "The transcript for this video is empty or contains only non-speech annotations."
        )

    title = fetch_video_title(video_id, timeout=title_timeout)
    return VideoTranscript(
        video_id=video_id,
        title=title,
        url=build_video_url(video_id),
        segments=segments,
        language=language,
        is_generated=is_generated,
    )
