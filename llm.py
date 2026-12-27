"""Gemini LLM answer generation grounded strictly in retrieved transcript context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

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

NOT_FOUND_MESSAGE = (
    "The answer could not be found in the video. "
    "Try rephrasing your question or processing a different video."
)


class LLMError(Exception):
    """Raised when LLM answer generation fails or is misconfigured."""


@dataclass(frozen=True)
class GeneratedAnswer:
    """Grounded answer produced by the LLM together with cited transcript chunks."""

    answer: str
    model: str
    sources: List[RetrievedChunk]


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


def generate_answer(
    question: str,
    chunks: Sequence[RetrievedChunk],
    api_key: Optional[str] = None,
    model: str = "gemini-2.5-flash",
    temperature: float = 0.2,
    max_tokens: int = 500,
) -> GeneratedAnswer:
    """Generate a concise, timestamp-grounded answer from retrieved transcript chunks."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise LLMError("Cannot generate an answer for an empty question.")

    if not chunks:
        return GeneratedAnswer(
            answer=NOT_FOUND_MESSAGE,
            model=model,
            sources=[],
        )

    resolved_key = (api_key or "").strip()
    if not resolved_key:
        raise LLMError(
            "Gemini API key is missing. Set GEMINI_API_KEY in your .env file "
            "or enter it in the sidebar to generate answers."
        )

    user_prompt = (
        f"Transcript Context:\n{build_context_block(chunks)}\n\n"
        f"Question: {cleaned_question}"
    )

    try:
        client = genai.Client(api_key=resolved_key)
        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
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

    content = (getattr(response, "text", None) or "").strip()

    return GeneratedAnswer(
        answer=content or NOT_FOUND_MESSAGE,
        model=model,
        sources=list(chunks),
    )
