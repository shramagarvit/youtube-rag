"""Focused unit tests for core YouTube RAG logic (no network or model downloads)."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import errors as genai_errors

import app
from chunking import chunk_transcript
from config import Settings, _get_float, _get_int, get_settings
from embeddings import EmbeddingModel
from llm import LLMError, NOT_FOUND_MESSAGE, generate_answer
from transcript import (
    TranscriptExtractionError,
    TranscriptSegment,
    VideoTranscript,
    build_timestamp_url,
    clean_transcript_text,
    extract_video_id,
    format_timestamp,
)
from vector_store import QdrantVectorStore, RetrievedChunk


class TranscriptHelpersTest(unittest.TestCase):
    def test_extract_video_id_variants(self) -> None:
        vid = "dQw4w9WgXcQ"
        valid_inputs = [
            vid,
            f"https://www.youtube.com/watch?v={vid}&t=12s",
            f"youtube.com/watch?v={vid}",
            f"https://youtu.be/{vid}?si=abc",
            f"https://www.youtu.be/{vid}",
            f"https://www.youtube.com/shorts/{vid}",
            f"https://www.youtube.com/embed/{vid}",
        ]
        for raw in valid_inputs:
            with self.subTest(raw=raw):
                self.assertEqual(extract_video_id(raw), vid)

    def test_extract_video_id_rejects_invalid(self) -> None:
        for bad in ["", "https://example.com/watch?v=dQw4w9WgXcQ", "https://youtube.com/watch?v=short"]:
            with self.subTest(bad=bad):
                with self.assertRaises(TranscriptExtractionError):
                    extract_video_id(bad)

    def test_clean_transcript_text(self) -> None:
        raw = "Hello &amp; [Music]  world\n(applause) ♪  test\xa0line"
        self.assertEqual(clean_transcript_text(raw), "Hello & world test line")

    def test_timestamp_helpers_and_total_duration(self) -> None:
        self.assertEqual(format_timestamp(65), "01:05")
        self.assertEqual(format_timestamp(3661), "1:01:01")
        self.assertEqual(
            build_timestamp_url("dQw4w9WgXcQ", 65.9),
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=65s",
        )
        transcript = VideoTranscript(
            video_id="dQw4w9WgXcQ",
            title="Test",
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            segments=[
                TranscriptSegment(text="late", start=10.0, duration=5.0),
                TranscriptSegment(text="early", start=0.0, duration=2.0),
            ],
        )
        self.assertEqual(transcript.total_duration, 15.0)


class ChunkingTest(unittest.TestCase):
    def test_no_duplicate_trailing_overlap_chunk(self) -> None:
        # First chunk flushes at sentence boundary; overlap retains segment B only.
        # Trailing loop must not re-emit [B] as a standalone duplicate chunk.
        transcript = VideoTranscript(
            video_id="dQw4w9WgXcQ",
            title="Test",
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            segments=[
                TranscriptSegment(text="one two three four", start=0.0, duration=5.0),
                TranscriptSegment(text="five six seven eight.", start=5.0, duration=5.0),
            ],
        )
        chunks = chunk_transcript(transcript, chunk_size_words=10, chunk_overlap_words=4)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "one two three four five six seven eight.")

    def test_oversized_segment_splits_and_interpolates(self) -> None:
        words = " ".join(f"w{i}" for i in range(10))
        transcript = VideoTranscript(
            video_id="dQw4w9WgXcQ",
            title="Test",
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            segments=[TranscriptSegment(text=words, start=10.0, duration=20.0)],
        )
        chunks = chunk_transcript(transcript, chunk_size_words=4, chunk_overlap_words=0)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].start, 10.0)
        self.assertEqual(chunks[-1].end, 30.0)

    def test_invalid_chunk_params_raise(self) -> None:
        transcript = VideoTranscript("dQw4w9WgXcQ", "Test", "https://youtu.be/dQw4w9WgXcQ", [])
        with self.assertRaises(ValueError):
            chunk_transcript(transcript, chunk_size_words=10, chunk_overlap_words=10)


class ConfigParsingTest(unittest.TestCase):
    def test_invalid_numeric_env_raises(self) -> None:
        with patch.dict(os.environ, {"TOP_K": "abc", "MIN_SIMILARITY_SCORE": "nope"}):
            with self.assertRaises(ValueError):
                _get_int("TOP_K", 5)
            with self.assertRaises(ValueError):
                _get_float("MIN_SIMILARITY_SCORE", 0.2)

    def test_phase1_defaults(self) -> None:
        defaults = Settings()
        self.assertEqual(defaults.embedding_model, "intfloat/multilingual-e5-small")
        self.assertEqual(defaults.qdrant_collection, "youtube_transcripts_v2")
        self.assertEqual(defaults.min_similarity_score, 0.75)
        with patch.dict(
            os.environ,
            {
                "EMBEDDING_MODEL": "",
                "QDRANT_COLLECTION": "",
                "MIN_SIMILARITY_SCORE": "",
            },
        ):
            loaded = get_settings()
            self.assertEqual(loaded.embedding_model, "intfloat/multilingual-e5-small")
            self.assertEqual(loaded.qdrant_collection, "youtube_transcripts_v2")
            self.assertEqual(loaded.min_similarity_score, 0.75)


class EmbeddingPrefixTest(unittest.TestCase):
    def test_e5_prefixes_passage_and_query_separately(self) -> None:
        class FakeVectorArray:
            def astype(self, _dtype: str) -> "FakeVectorArray":
                return self

            def tolist(self) -> list[list[float]]:
                return [[0.5, 0.5]]

        seen_inputs: list[list[str]] = []
        fake_model = MagicMock()

        def fake_encode(texts, **_kwargs):
            seen_inputs.append(list(texts))
            return FakeVectorArray()

        fake_model.encode.side_effect = fake_encode

        embedder = EmbeddingModel("intfloat/multilingual-e5-small")
        embedder._model = fake_model
        embedder.embed_texts(["hello world"])
        embedder.embed_query("what is this?")

        self.assertEqual(seen_inputs[0], ["passage: hello world"])
        self.assertEqual(seen_inputs[1], ["query: what is this?"])

    def test_non_e5_model_has_no_prefix(self) -> None:
        class FakeVectorArray:
            def astype(self, _dtype: str) -> "FakeVectorArray":
                return self

            def tolist(self) -> list[list[float]]:
                return [[0.5, 0.5]]

        fake_model = MagicMock()
        fake_model.encode.return_value = FakeVectorArray()

        embedder = EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")
        embedder._model = fake_model
        embedder.embed_texts(["hello world"])
        embedder.embed_query("what is this?")

        self.assertEqual(fake_model.encode.call_args_list[0].args[0], ["hello world"])
        self.assertEqual(fake_model.encode.call_args_list[1].args[0], ["what is this?"])


class LinkifyTest(unittest.TestCase):
    def test_linkifies_bare_citations_and_skips_links_and_code(self) -> None:
        source = RetrievedChunk(
            score=0.9,
            video_id="dQw4w9WgXcQ",
            video_title="Test",
            text="sample",
            start=135.0,
            end=150.0,
            chunk_index=0,
            timestamp_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=135s",
        )
        text = "See [2:15], already [[02:15]](https://example.com), and `[02:15]`."
        linked = app._linkify_answer_timestamps(text, [source])
        self.assertIn(
            "See [[2:15]](https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=135s)", linked
        )
        self.assertIn("[[02:15]](https://example.com)", linked)
        self.assertIn("`[02:15]`", linked)


class VectorStoreTest(unittest.TestCase):
    def test_upsert_then_delete_stale_keeps_new_and_other_videos(self) -> None:
        store = QdrantVectorStore(collection_name="test_col", mode="local", path=":memory:")
        t1 = VideoTranscript(
            "aaaaaaaaaaa", "Video A", "https://www.youtube.com/watch?v=aaaaaaaaaaa",
            [TranscriptSegment("alpha beta gamma.", 0.0, 5.0)],
        )
        t2 = VideoTranscript(
            "bbbbbbbbbbb", "Video B", "https://www.youtube.com/watch?v=bbbbbbbbbbb",
            [TranscriptSegment("delta epsilon zeta.", 0.0, 5.0)],
        )
        old_a = chunk_transcript(t1, chunk_size_words=10, chunk_overlap_words=0)
        b_chunks = chunk_transcript(t2, chunk_size_words=10, chunk_overlap_words=0)
        store.upsert_chunks(old_a + b_chunks, [[1.0, 0.0], [0.0, 1.0]])

        t1_new = VideoTranscript(
            "aaaaaaaaaaa", "Video A", "https://www.youtube.com/watch?v=aaaaaaaaaaa",
            [TranscriptSegment("updated content here.", 0.0, 5.0)],
        )
        new_a = chunk_transcript(t1_new, chunk_size_words=10, chunk_overlap_words=0)
        store.upsert_chunks(new_a, [[1.0, 0.0]])
        store.delete_video_chunks("aaaaaaaaaaa", exclude_ids=[c.chunk_id for c in new_a])

        hits_a = store.search([1.0, 0.0], top_k=5, video_id="aaaaaaaaaaa")
        hits_b = store.search([0.0, 1.0], top_k=5, video_id="bbbbbbbbbbb")
        self.assertEqual([h.text for h in hits_a], ["updated content here."])
        self.assertEqual(
            hits_a[0].timestamp_url,
            "https://www.youtube.com/watch?v=aaaaaaaaaaa&t=0s",
        )
        self.assertEqual([h.text for h in hits_b], ["delta epsilon zeta."])


class GeminiLLMTest(unittest.TestCase):
    def _chunk(self) -> RetrievedChunk:
        return RetrievedChunk(
            score=0.9,
            video_id="dQw4w9WgXcQ",
            video_title="Test",
            text="sample transcript line",
            start=10.0,
            end=20.0,
            chunk_index=0,
            timestamp_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s",
        )

    def test_empty_chunks_and_missing_key(self) -> None:
        res = generate_answer("What?", [], api_key="")
        self.assertEqual(res.answer, NOT_FOUND_MESSAGE)
        with self.assertRaises(LLMError):
            generate_answer("What?", [self._chunk()], api_key="")

    def test_generate_answer_calls_gemini_and_maps_errors(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="Grounded answer [00:10]."
        )
        with patch("llm.genai.Client", return_value=mock_client) as client_cls:
            res = generate_answer("What?", [self._chunk()], api_key="test-key")
        client_cls.assert_called_once_with(api_key="test-key")
        kwargs = mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(kwargs["model"], "gemini-2.5-flash")
        self.assertEqual(kwargs["config"].max_output_tokens, 500)
        self.assertEqual(res.answer, "Grounded answer [00:10].")

        api_err = genai_errors.APIError(
            400, {"error": {"message": "API_KEY_INVALID"}}
        )
        mock_client.models.generate_content.side_effect = api_err
        with patch("llm.genai.Client", return_value=mock_client):
            with self.assertRaisesRegex(LLMError, "rejected the API key"):
                generate_answer("What?", [self._chunk()], api_key="bad-key")

        mock_client.models.generate_content.side_effect = genai_errors.APIError(
            429, {"error": {"message": "RESOURCE_EXHAUSTED"}}
        )
        with patch("llm.genai.Client", return_value=mock_client):
            with self.assertRaisesRegex(LLMError, "rate limit or quota"):
                generate_answer("What?", [self._chunk()], api_key="test-key")


if __name__ == "__main__":
    unittest.main()
