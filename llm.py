"""OpenAI LLM answer generation grounded strictly in retrieved transcript context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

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
    model: str = "gpt-4o-mini",
    base_url: Optional[str] = None,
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
            "OpenAI API key is missing. Set OPENAI_API_KEY in your .env file "
            "or enter it in the sidebar to generate answers."
        )

    client_kwargs = {"api_key": resolved_key}
    if base_url and base_url.strip():
        client_kwargs["base_url"] = base_url.strip()

    user_prompt = (
        f"Transcript Context:\n{build_context_block(chunks)}\n\n"
        f"Question: {cleaned_question}"
    )

    try:
        client = OpenAI(**client_kwargs)
        response = client.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
    except AuthenticationError as exc:
        raise LLMError(
            "OpenAI rejected the API key. Please check OPENAI_API_KEY and try again."
        ) from exc
    except RateLimitError as exc:
        raise LLMError(
            "OpenAI API rate limit or quota exceeded. Please wait a moment and try again."
        ) from exc
    except (APIConnectionError, APITimeoutError) as exc:
        raise LLMError(
            "Could not reach the OpenAI API due to a network or timeout error. "
            "Please try again."
        ) from exc
    except APIError as exc:
        raise LLMError(f"OpenAI API returned an error: {exc}") from exc
    except Exception as exc:
        raise LLMError(f"Unexpected error calling OpenAI API: {exc}") from exc

    content = ""
    if response.choices and response.choices[0].message:
        content = (response.choices[0].message.content or "").strip()

    return GeneratedAnswer(
        answer=content or NOT_FOUND_MESSAGE,
        model=model,
        sources=list(chunks),
    )
