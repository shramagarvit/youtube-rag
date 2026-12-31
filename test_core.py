"""Focused unit tests for core YouTube RAG logic (no network or model downloads)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import errors as genai_errors, types as genai_types

import app
from chunking import chunk_transcript
from config import Settings, _get_float, _get_int, get_settings
from embeddings import EmbeddingModel
from ingestion import ingest_video
from llm import (
    LLMError,
    NOT_FOUND_MESSAGE,
    generate_answer,
    generate_quiz_and_flashcards,
    generate_summary_and_chapters,
    parse_quiz_payload,
)
from storage import RevisionStore, compute_next_review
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
        self.assertEqual(defaults.gemini_model, "gemini-3.5-flash-lite")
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
        self.assertEqual(kwargs["model"], "gemini-3.5-flash-lite")
        self.assertEqual(kwargs["config"].max_output_tokens, 1500)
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

    def test_follow_up_includes_chat_history(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="Follow-up answer [00:10]."
        )
        with patch("llm.genai.Client", return_value=mock_client):
            generate_answer(
                "Why?",
                [self._chunk()],
                api_key="test-key",
                chat_history=[("What happened?", "Something happened.")],
            )
        sent = mock_client.models.generate_content.call_args.kwargs["contents"]
        self.assertIn("Recent Conversation:", sent)
        self.assertIn("User: What happened?", sent)
        self.assertIn("Assistant: Something happened.", sent)

    def test_long_summary_runs_in_parts_and_merges(self) -> None:
        chunks = [
            RetrievedChunk(
                score=1.0,
                video_id="dQw4w9WgXcQ",
                video_title="Long",
                text="word " * 40,
                start=float(i * 60),
                end=float(i * 60 + 50),
                chunk_index=i,
                timestamp_url=f"https://www.youtube.com/watch?v=dQw4w9WgXcQ&t={i * 60}s",
            )
            for i in range(4)
        ]
        replies = [
            json.dumps({"summary": "Part 1", "chapters": [{"title": "Intro", "start_seconds": 0, "summary": "Start"}]}),
            json.dumps({"summary": "Part 2", "chapters": [{"title": "Deep", "start_seconds": 120, "summary": "More"}]}),
            json.dumps({"summary": "Combined overview", "chapters": [
                {"title": "Intro", "start_seconds": 0, "summary": "Start"},
                {"title": "Deep", "start_seconds": 120, "summary": "More"},
            ]}),
        ]
        with patch("llm._call_gemini", side_effect=replies) as fake_call:
            res = generate_summary_and_chapters(
                chunks, api_key="test-key", max_part_chars=450
            )
        self.assertEqual(fake_call.call_count, 3)
        self.assertEqual(res["summary"], "Combined overview")
        self.assertEqual([c["start_seconds"] for c in res["chapters"]], [0, 120])

    def test_parse_quiz_payload_handles_fences(self) -> None:
        raw = """```json
        {
          "questions": [
            {"question": "Q1?", "options": ["a", "b"], "answer_index": 1, "explanation": "Because", "timestamp_seconds": 42}
          ],
          "flashcards": [
            {"front": "Term", "back": "Def", "timestamp_seconds": 90}
          ]
        }
        ```"""
        parsed = parse_quiz_payload(raw)
        self.assertEqual(len(parsed["questions"]), 1)
        self.assertEqual(parsed["questions"][0]["timestamp_seconds"], 42)
        self.assertEqual(parsed["flashcards"][0]["timestamp_seconds"], 90)

    def test_empty_response_and_server_error(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(text="")
        with patch("llm.genai.Client", return_value=mock_client):
            res = generate_answer("What?", [self._chunk()], api_key="test-key")
        self.assertEqual(res.answer, NOT_FOUND_MESSAGE)

        mock_client.models.generate_content.side_effect = genai_errors.APIError(
            500, {"error": {"message": "INTERNAL"}}
        )
        with patch("llm.genai.Client", return_value=mock_client):
            with self.assertRaisesRegex(LLMError, "Gemini API returned an error"):
                generate_answer("What?", [self._chunk()], api_key="test-key")

    def test_parse_quiz_skips_malformed_and_rejects_empty(self) -> None:
        raw = json.dumps(
            {
                "questions": [
                    {"question": "Bad opts", "options": ["only one"], "answer_index": 0},
                    {"question": "Bad idx", "options": ["a", "b"], "answer_index": 5},
                    {
                        "question": "Valid?",
                        "options": ["a", "b", "c", "d"],
                        "answer_index": 2,
                        "explanation": "Right",
                        "timestamp_seconds": "12.9",
                    },
                ],
                "flashcards": [
                    {"front": "Missing back", "back": ""},
                    {"front": "F1", "back": "B1", "timestamp_seconds": -5},
                ],
            }
        )
        parsed = parse_quiz_payload(raw)
        self.assertEqual([q["question"] for q in parsed["questions"]], ["Valid?"])
        self.assertEqual(parsed["questions"][0]["timestamp_seconds"], 12)
        self.assertEqual(len(parsed["flashcards"]), 1)
        self.assertEqual(parsed["flashcards"][0]["timestamp_seconds"], 0)

        with self.assertRaises(LLMError):
            parse_quiz_payload("not json")
        with self.assertRaises(LLMError):
            parse_quiz_payload(json.dumps({"questions": [], "flashcards": []}))

    def test_generate_quiz_and_flashcards_uses_fake_gemini_response(self) -> None:
        fake_json = json.dumps(
            {
                "questions": [
                    {
                        "question": "What?",
                        "options": ["a", "b", "c", "d"],
                        "answer_index": 0,
                        "explanation": "From video",
                        "timestamp_seconds": 10,
                    }
                ],
                "flashcards": [{"front": "Key", "back": "Value", "timestamp_seconds": 10}],
            }
        )
        with patch("llm._call_gemini", return_value=fake_json) as fake_call:
            out = generate_quiz_and_flashcards([self._chunk()], api_key="test-key")
        self.assertTrue(fake_call.call_args.kwargs["json_mode"])
        self.assertEqual(fake_call.call_args.kwargs["max_tokens"], 8000)
        self.assertEqual(fake_call.call_args.kwargs["model"], "gemini-3.5-flash-lite")
        self.assertEqual(len(out["questions"]), 1)
        self.assertEqual(len(out["flashcards"]), 1)

    def test_cutoff_response_raises_clear_error(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="Partial...",
            candidates=[SimpleNamespace(finish_reason=genai_types.FinishReason.MAX_TOKENS)],
        )
        with patch("llm.genai.Client", return_value=mock_client):
            with self.assertRaisesRegex(LLMError, "cut off"):
                generate_answer("What?", [self._chunk()], api_key="test-key")

    def test_summary_uses_8000_max_tokens(self) -> None:
        fake_summary = json.dumps({"summary": "Short", "chapters": []})
        with patch("llm._call_gemini", return_value=fake_summary) as fake_call:
            generate_summary_and_chapters([self._chunk()], api_key="test-key")
        self.assertEqual(fake_call.call_args.kwargs["max_tokens"], 8000)
        self.assertEqual(fake_call.call_args.kwargs["model"], "gemini-3.5-flash-lite")


class IngestionTest(unittest.TestCase):
    def test_ingest_video_indexes_and_replaces_stale_chunks(self) -> None:
        store = QdrantVectorStore(collection_name="test_ing", mode="local", path=":memory:")
        fake_embedder = MagicMock(spec=EmbeddingModel)
        fake_embedder.embed_texts.side_effect = lambda texts: [[1.0, 0.0]] * len(texts)

        v1 = VideoTranscript(
            "aaaaaaaaaaa",
            "Demo Video",
            "https://www.youtube.com/watch?v=aaaaaaaaaaa",
            [TranscriptSegment("old transcript content.", 0.0, 5.0)],
            language="en",
            is_generated=False,
        )
        progress: list[float] = []
        with patch("ingestion.fetch_transcript", return_value=v1):
            res = ingest_video(
                "https://www.youtube.com/watch?v=aaaaaaaaaaa",
                fake_embedder,
                store,
                chunk_size_words=20,
                chunk_overlap_words=0,
                progress_callback=lambda _msg, frac: progress.append(frac),
            )
        self.assertEqual(res.video_id, "aaaaaaaaaaa")
        self.assertEqual(res.chunk_count, 1)
        self.assertEqual(progress[-1], 1.0)
        self.assertEqual([c.text for c in store.get_video_chunks("aaaaaaaaaaa")], ["old transcript content."])

        v2 = VideoTranscript(
            "aaaaaaaaaaa",
            "Demo Video",
            "https://www.youtube.com/watch?v=aaaaaaaaaaa",
            [TranscriptSegment("new transcript content.", 0.0, 5.0)],
            language="en",
            is_generated=False,
        )
        with patch("ingestion.fetch_transcript", return_value=v2):
            ingest_video("aaaaaaaaaaa", fake_embedder, store, chunk_size_words=20, chunk_overlap_words=0)
        self.assertEqual([c.text for c in store.get_video_chunks("aaaaaaaaaaa")], ["new transcript content."])

    def test_ingest_failure_keeps_previous_chunks(self) -> None:
        store = QdrantVectorStore(collection_name="test_safe", mode="local", path=":memory:")
        fake_embedder = MagicMock(spec=EmbeddingModel)
        fake_embedder.embed_texts.side_effect = lambda texts: [[1.0, 0.0]] * len(texts)

        v1 = VideoTranscript(
            "aaaaaaaaaaa",
            "Demo Video",
            "https://www.youtube.com/watch?v=aaaaaaaaaaa",
            [TranscriptSegment("original safe content.", 0.0, 5.0)],
        )
        with patch("ingestion.fetch_transcript", return_value=v1):
            ingest_video("aaaaaaaaaaa", fake_embedder, store, chunk_size_words=20, chunk_overlap_words=0)

        v2 = VideoTranscript(
            "aaaaaaaaaaa",
            "Demo Video",
            "https://www.youtube.com/watch?v=aaaaaaaaaaa",
            [TranscriptSegment("broken replacement.", 0.0, 5.0)],
        )
        with (
            patch("ingestion.fetch_transcript", return_value=v2),
            patch.object(store, "upsert_chunks", side_effect=RuntimeError("boom")),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                ingest_video("aaaaaaaaaaa", fake_embedder, store, chunk_size_words=20, chunk_overlap_words=0)

        self.assertEqual([c.text for c in store.get_video_chunks("aaaaaaaaaaa")], ["original safe content."])


class RevisionStoreTest(unittest.TestCase):
    def test_spaced_repetition_schedule_1_3_7(self) -> None:
        day0 = date(2026, 12, 31)
        self.assertEqual(compute_next_review(0, False, day0), (0, (day0 + timedelta(days=1)).isoformat()))
        self.assertEqual(compute_next_review(0, True, day0), (1, (day0 + timedelta(days=3)).isoformat()))
        self.assertEqual(compute_next_review(1, True, day0), (2, (day0 + timedelta(days=7)).isoformat()))
        self.assertIsNone(compute_next_review(2, True, day0))

    def test_sqlite_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "rev.db")
            day0 = date(2026, 12, 31)

            store = RevisionStore(db_path)
            store.save_summary("aaaaaaaaaaa", "Vid", "Overview", [{"title": "Intro", "start_seconds": 0, "summary": "Hi"}])
            quiz_id = store.save_quiz("aaaaaaaaaaa", "Vid", [{"question": "Q?"}], [{"front": "F", "back": "B"}])
            store.save_score(quiz_id, "aaaaaaaaaaa", 3, 5)
            store.save_note("aaaaaaaaaaa", "Remember this!")
            store.record_wrong_answer(
                "aaaaaaaaaaa", "Vid", "quiz:1:0", "quiz", "Q?", "A", "Exp", 15, today=day0
            )

            reopened = RevisionStore(db_path)
            self.assertEqual(reopened.get_summary("aaaaaaaaaaa")["summary"], "Overview")
            self.assertEqual(reopened.get_latest_quiz("aaaaaaaaaaa")["id"], quiz_id)
            self.assertEqual(reopened.list_scores("aaaaaaaaaaa")[0]["score"], 3)
            self.assertEqual(reopened.get_note("aaaaaaaaaaa"), "Remember this!")
            self.assertEqual(reopened.list_due_items(today=day0), [])
            due = reopened.list_due_items(today=day0 + timedelta(days=1))
            self.assertEqual(len(due), 1)
            next_due = reopened.review_item(int(due[0]["id"]), correct=True, today=day0 + timedelta(days=1))
            self.assertEqual(next_due, (day0 + timedelta(days=4)).isoformat())

    def test_vector_store_get_video_chunks_ordered(self) -> None:
        store = QdrantVectorStore(collection_name="test_order", mode="local", path=":memory:")
        transcript = VideoTranscript(
            "ccccccccccc",
            "Order Test",
            "https://www.youtube.com/watch?v=ccccccccccc",
            [
                TranscriptSegment("first sentence.", 0.0, 5.0),
                TranscriptSegment("second sentence.", 5.0, 5.0),
            ],
        )
        chunks = chunk_transcript(transcript, chunk_size_words=2, chunk_overlap_words=0)
        store.upsert_chunks(chunks, [[1.0, 0.0]] * len(chunks))
        loaded = store.get_video_chunks("ccccccccccc")
        self.assertEqual([c.chunk_index for c in loaded], list(range(len(chunks))))

    def test_review_progression_reset_mastery_and_dedup(self) -> None:
        store = RevisionStore(":memory:")
        day0 = date(2026, 12, 31)
        due1 = store.record_wrong_answer(
            "aaaaaaaaaaa", "Vid", "quiz:1:0", "quiz", "Q?", "A", "Exp", 10, today=day0
        )
        # Re-recording the same item key updates instead of creating a duplicate row.
        store.record_wrong_answer(
            "aaaaaaaaaaa", "Vid", "quiz:1:0", "quiz", "Q?", "A2", "Exp2", 12, today=day0
        )
        items = store.list_all_revise_items("aaaaaaaaaaa")
        self.assertEqual(len(items), 1)
        self.assertEqual(due1, (day0 + timedelta(days=1)).isoformat())
        item_id = int(items[0]["id"])

        # Step 0 -> 1 (3 days), then miss -> reset to step 0 (1 day).
        day1 = day0 + timedelta(days=1)
        self.assertEqual(store.review_item(item_id, True, today=day1), (day1 + timedelta(days=3)).isoformat())
        day4 = day1 + timedelta(days=3)
        self.assertEqual(store.review_item(item_id, False, today=day4), (day4 + timedelta(days=1)).isoformat())

        # Advance 1 -> 3 -> 7 -> mastered (removed).
        day5 = day4 + timedelta(days=1)
        self.assertEqual(store.review_item(item_id, True, today=day5), (day5 + timedelta(days=3)).isoformat())
        day8 = day5 + timedelta(days=3)
        self.assertEqual(store.review_item(item_id, True, today=day8), (day8 + timedelta(days=7)).isoformat())
        day15 = day8 + timedelta(days=7)
        self.assertIsNone(store.review_item(item_id, True, today=day15))
        self.assertEqual(store.list_all_revise_items("aaaaaaaaaaa"), [])


if __name__ == "__main__":
    unittest.main()
