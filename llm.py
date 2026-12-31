"""Gemini LLM answer generation and revision material helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from google import genai
from google.genai import errors, types

from transcript import format_timestamp
from vector_store import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a precise assistant answering questions about a YouTube video using ONLY "
    "the provided transcript excerpts.\n"
    "Rules:\n"
    "1. Rely strictly on facts explicitly supported by the transcript context. Do not "
    "use outside knowledge or speculate.\n"
    "2. Keep the answer concise, clear, and well-structured.\n"
    "3. Reference the exact start timestamps (e.g., [02:15]) inline next to claims "
    "supported by each excerpt.\n"
    "4. If the transcript context does not contain enough information to answer the "
    "question, clearly state that the answer could not be found in the video."
)

SUMMARY_SYSTEM_PROMPT = (
    "You summarize YouTube video transcripts faithfully using ONLY the provided text. "
    "Do not invent facts or timestamps. Respond strictly with valid JSON."
)

QUIZ_SYSTEM_PROMPT = (
    "You create study quizzes and flashcards from YouTube video transcripts using ONLY "
    "the provided text. Every item must include a real start timestamp in whole seconds "
    "from the transcript. Respond strictly with valid JSON."
)

NOT_FOUND_MESSAGE = (
    "The answer could not be found in the video. "
    "Try rephrasing your question or processing a different video."
)

JSON_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class LLMError(Exception):
    """Raised when LLM generation fails or returns unusable output."""


@dataclass(frozen=True)
class GeneratedAnswer:
    """Grounded answer produced by the LLM together with cited transcript chunks."""

    answer: str
    model: str
    sources: List[RetrievedChunk]


def _call_gemini(
    prompt: str,
    system_instruction: str,
    api_key: Optional[str],
    model: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool = False,
) -> str:
    resolved_key = (api_key or "").strip()
    if not resolved_key:
        raise LLMError(
            "Gemini API key is missing. Set GEMINI_API_KEY in your .env file "
            "or enter it in the sidebar."
        )

    config_kwargs = {
        "system_instruction": system_instruction,
        "temperature": temperature,
        "max_output_tokens": max_tokens,
    }
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"

    try:
        client = genai.Client(api_key=resolved_key)
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
    except errors.APIError as exc:
        code = getattr(exc, "code", None)
        message = str(exc)
        if code in {401, 403} or (code == 400 and "API_KEY" in message.upper()):
            raise LLMError(
                "Gemini rejected the API key. Please check GEMINI_API_KEY and try again."
            ) from exc
        if code == 429:
            raise LLMError(
                "Gemini API rate limit or quota exceeded. Please wait a moment and try again."
            ) from exc
        raise LLMError(f"Gemini API returned an error: {exc}") from exc
    except Exception as exc:
        raise LLMError(f"Unexpected error calling Gemini API: {exc}") from exc

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        reason = getattr(candidates[0], "finish_reason", None)
        if reason == types.FinishReason.MAX_TOKENS or str(reason).endswith("MAX_TOKENS"):
            raise LLMError(
                "Gemini's response was cut off (output token limit reached). "
                "Try fewer questions/flashcards or a more specific question."
            )

    return (getattr(response, "text", None) or "").strip()


def _parse_json_object(raw: str) -> Dict[str, object]:
    cleaned = JSON_FENCE_PATTERN.sub("", (raw or "").strip()).strip()
    if not cleaned:
        raise LLMError("Gemini returned an empty response.")
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Gemini returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMError("Expected a JSON object from Gemini.")
    return parsed


def _to_nonneg_int(value: object, default: int = 0) -> int:
    try:
        return max(0, int(float(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def build_context_block(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with titles, timestamps, and URLs for the LLM prompt."""
    sections: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        start_label = format_timestamp(chunk.start)
        end_label = format_timestamp(chunk.end)
        sections.append(
            f"[Excerpt {idx}]\n"
            f"Video: {chunk.video_title}\n"
            f"Timestamp: {start_label} - {end_label} ({chunk.timestamp_url})\n"
            f"Similarity Score: {chunk.score:.3f}\n"
            f"Transcript:\n{chunk.text}"
        )
    return "\n\n".join(sections)


def _format_transcript_line(chunk: RetrievedChunk) -> str:
    return f"[{int(chunk.start)}s | {format_timestamp(chunk.start)}] {chunk.text}"


def batch_transcript_parts(
    chunks: Sequence[RetrievedChunk], max_chars: int = 18000
) -> List[str]:
    """Split an ordered transcript into char-bounded parts for long-video processing."""
    parts: List[str] = []
    current: List[str] = []
    current_len = 0
    for chunk in chunks:
        line = _format_transcript_line(chunk)
        if current and current_len + len(line) + 1 > max_chars:
            parts.append("\n".join(current))
            current = []
            current_len = 0
        current.append(line)
        current_len += len(line) + 1
    if current:
        parts.append("\n".join(current))
    return parts


def parse_summary_payload(raw: str) -> Dict[str, object]:
    """Parse and validate summary + timestamped chapters JSON from Gemini."""
    data = _parse_json_object(raw)
    summary = str(data.get("summary", "")).strip()
    if not summary:
        raise LLMError("Summary JSON did not contain a summary.")

    chapters: List[Dict[str, object]] = []
    raw_chapters = data.get("chapters", [])
    if isinstance(raw_chapters, list):
        for item in raw_chapters:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            if not title:
                continue
            chapters.append(
                {
                    "title": title,
                    "start_seconds": _to_nonneg_int(item.get("start_seconds", 0)),
                    "summary": str(item.get("summary", "")).strip(),
                }
            )
    chapters.sort(key=lambda ch: int(ch["start_seconds"]))
    return {"summary": summary, "chapters": chapters}


def parse_quiz_payload(raw: str) -> Dict[str, List[Dict[str, object]]]:
    """Parse and validate quiz questions and flashcards JSON from Gemini."""
    data = _parse_json_object(raw)
    questions: List[Dict[str, object]] = []
    raw_questions = data.get("questions", [])
    if isinstance(raw_questions, list):
        for item in raw_questions:
            if not isinstance(item, dict):
                continue
            prompt = str(item.get("question", "")).strip()
            options = [str(o).strip() for o in (item.get("options") or []) if str(o).strip()]
            if not prompt or len(options) < 2:
                continue
            ans_idx = _to_nonneg_int(item.get("answer_index", 0))
            if ans_idx >= len(options):
                continue
            questions.append(
                {
                    "question": prompt,
                    "options": options,
                    "answer_index": ans_idx,
                    "explanation": str(item.get("explanation", "")).strip(),
                    "timestamp_seconds": _to_nonneg_int(item.get("timestamp_seconds", 0)),
                }
            )

    flashcards: List[Dict[str, object]] = []
    raw_cards = data.get("flashcards", [])
    if isinstance(raw_cards, list):
        for item in raw_cards:
            if not isinstance(item, dict):
                continue
            front = str(item.get("front", "")).strip()
            back = str(item.get("back", "")).strip()
            if not front or not back:
                continue
            flashcards.append(
                {
                    "front": front,
                    "back": back,
                    "timestamp_seconds": _to_nonneg_int(item.get("timestamp_seconds", 0)),
                }
            )

    if not questions and not flashcards:
        raise LLMError("Quiz JSON contained no valid questions or flashcards.")
    return {"questions": questions, "flashcards": flashcards}


def generate_answer(
    question: str,
    chunks: Sequence[RetrievedChunk],
    api_key: Optional[str] = None,
    model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.2,
    max_tokens: int = 1500,
    chat_history: Optional[Sequence[tuple[str, str]]] = None,
) -> GeneratedAnswer:
    """Generate a concise, timestamp-grounded answer (with optional recent chat history)."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise LLMError("Cannot generate an answer for an empty question.")

    if not chunks:
        return GeneratedAnswer(
            answer=NOT_FOUND_MESSAGE,
            model=model,
            sources=[],
        )

    history_block = ""
    if chat_history:
        recent = list(chat_history)[-5:]
        turns = [f"User: {q}\nAssistant: {a}" for q, a in recent if q.strip()]
        if turns:
            history_block = "Recent Conversation:\n" + "\n\n".join(turns) + "\n\n"

    user_prompt = (
        f"{history_block}"
        f"Transcript Context:\n{build_context_block(chunks)}\n\n"
        f"Question: {cleaned_question}"
    )

    content = _call_gemini(
        prompt=user_prompt,
        system_instruction=SYSTEM_PROMPT,
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return GeneratedAnswer(
        answer=content or NOT_FOUND_MESSAGE,
        model=model,
        sources=list(chunks),
    )


def generate_summary_and_chapters(
    chunks: Sequence[RetrievedChunk],
    api_key: Optional[str] = None,
    model: str = "gemini-3.5-flash-lite",
    max_part_chars: int = 18000,
) -> Dict[str, object]:
    """Summarize the full transcript and build timestamped chapters (handles long videos in parts)."""
    if not chunks:
        raise LLMError("No transcript chunks available to summarize.")

    schema_hint = (
        'Return JSON: {"summary": "concise overview paragraph", '
        '"chapters": [{"title": "short chapter title", "start_seconds": 0, '
        '"summary": "one-sentence chapter summary"}]}'
    )
    parts = batch_transcript_parts(chunks, max_chars=max_part_chars)

    if len(parts) == 1:
        raw = _call_gemini(
            prompt=f"{schema_hint}\n\nTranscript:\n{parts[0]}",
            system_instruction=SUMMARY_SYSTEM_PROMPT,
            api_key=api_key,
            model=model,
            temperature=0.2,
            max_tokens=8000,
            json_mode=True,
        )
        return parse_summary_payload(raw)

    # Map-reduce for long videos so the entire transcript is covered without truncation.
    part_results: List[str] = []
    for idx, part_text in enumerate(parts, start=1):
        raw_part = _call_gemini(
            prompt=(
                f"Part {idx} of {len(parts)}. {schema_hint}\n\n"
                f"Transcript Part:\n{part_text}"
            ),
            system_instruction=SUMMARY_SYSTEM_PROMPT,
            api_key=api_key,
            model=model,
            temperature=0.2,
            max_tokens=8000,
            json_mode=True,
        )
        parsed = parse_summary_payload(raw_part)
        part_results.append(json.dumps({"part": idx, **parsed}))

    merged_raw = _call_gemini(
        prompt=(
            "Combine these sequential part summaries and chapters into one cohesive "
            f"video summary and ordered chapter list. {schema_hint}\n\n"
            + "\n\n".join(part_results)
        ),
        system_instruction=SUMMARY_SYSTEM_PROMPT,
        api_key=api_key,
        model=model,
        temperature=0.2,
        max_tokens=8000,
        json_mode=True,
    )
    return parse_summary_payload(merged_raw)


def _sample_transcript_for_quiz(
    chunks: Sequence[RetrievedChunk], max_chars: int = 20000
) -> str:
    lines = [_format_transcript_line(chunk) for chunk in chunks]
    full = "\n".join(lines)
    if len(full) <= max_chars:
        return full
    # shortcut: evenly sample lines to cover start-to-end; use part summaries if deeper detail is needed.
    target_count = max(1, int(len(lines) * (max_chars / len(full))))
    step = len(lines) / target_count
    sampled = [lines[int(i * step)] for i in range(target_count)]
    return "\n".join(sampled)


def generate_quiz_and_flashcards(
    chunks: Sequence[RetrievedChunk],
    api_key: Optional[str] = None,
    model: str = "gemini-3.5-flash-lite",
    num_questions: int = 5,
    num_flashcards: int = 5,
) -> Dict[str, List[Dict[str, object]]]:
    """Generate timestamp-linked multiple-choice questions and flashcards."""
    if not chunks:
        raise LLMError("No transcript chunks available to build a quiz.")

    transcript_text = _sample_transcript_for_quiz(chunks)
    prompt = (
        f"Create {num_questions} multiple-choice quiz questions (4 options each) and "
        f"{num_flashcards} flashcards grounded only in this transcript. "
        "Each item must cite a real start timestamp in whole seconds (e.g. from '[125s | 02:05]').\n"
        'Return JSON: {"questions": [{"question": "...", "options": ["a","b","c","d"], '
        '"answer_index": 0, "explanation": "...", "timestamp_seconds": 0}], '
        '"flashcards": [{"front": "...", "back": "...", "timestamp_seconds": 0}]}\n\n'
        f"Transcript:\n{transcript_text}"
    )
    raw = _call_gemini(
        prompt=prompt,
        system_instruction=QUIZ_SYSTEM_PROMPT,
        api_key=api_key,
        model=model,
        temperature=0.3,
        max_tokens=8000,
        json_mode=True,
    )
    return parse_quiz_payload(raw)
