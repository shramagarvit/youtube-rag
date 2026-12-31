"""Streamlit frontend for the YouTube Timestamp-Based RAG Application."""

from __future__ import annotations

import html
import re
from typing import Dict, List, Optional

import streamlit as st
import streamlit.components.v1 as components

from config import Settings, get_settings
from embeddings import EmbeddingError, EmbeddingModel
from ingestion import IngestionResult, ingest_video
from llm import (
    GeneratedAnswer,
    LLMError,
    generate_answer,
    generate_quiz_and_flashcards,
    generate_summary_and_chapters,
)
from retrieval import RetrievalError, retrieve_relevant_chunks
from storage import REVIEW_INTERVALS_DAYS, RevisionStore
from transcript import (
    TranscriptExtractionError,
    build_timestamp_url,
    build_video_url,
    format_timestamp,
)
from vector_store import (
    QdrantVectorStore,
    RetrievedChunk,
    VectorStoreConnectionError,
    VectorStoreError,
)

# Skip existing markdown links (including [[MM:SS]](url)) and inline code spans.
TIMESTAMP_PATTERN = re.compile(
    r"`[^`]*`|\[(?:[^\[\]]|\[[^\]]*\])*\]\([^)]*\)|\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]"
)


@st.cache_resource(show_spinner=False)
def get_embedding_model(model_name: str) -> EmbeddingModel:
    """Cache the Sentence Transformers wrapper across Streamlit reruns."""
    return EmbeddingModel(model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_vector_store(
    collection_name: str,
    mode: str,
    url: str,
    api_key: str,
    path: str,
    timeout: float,
    hnsw_m: int,
    hnsw_ef_construct: int,
    hnsw_search_ef: int,
) -> QdrantVectorStore:
    """Cache the QdrantVectorStore so local disk storage does not lock on reruns."""
    return QdrantVectorStore(
        collection_name=collection_name,
        mode=mode,
        url=url,
        api_key=api_key,
        path=path,
        timeout=timeout,
        hnsw_m=hnsw_m,
        hnsw_ef_construct=hnsw_ef_construct,
        hnsw_search_ef=hnsw_search_ef,
    )


@st.cache_resource(show_spinner=False)
def get_revision_store(db_path: str) -> RevisionStore:
    """Cache the SQLite revision store across Streamlit reruns."""
    return RevisionStore(db_path=db_path)


def _timestamp_label_to_seconds(label: str) -> int:
    parts = [int(p) for p in label.split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return 0


def _linkify_answer_timestamps(
    answer_text: str, sources: List[RetrievedChunk]
) -> str:
    """Convert inline [MM:SS] citations into clickable markdown links when possible."""
    if not sources:
        return answer_text

    # Map formatted start timestamps from retrieved sources to their exact URLs.
    url_by_label: Dict[str, str] = {
        format_timestamp(chunk.start): chunk.timestamp_url for chunk in sources
    }
    primary_video_id = sources[0].video_id
    all_same_video = all(chunk.video_id == primary_video_id for chunk in sources)

    def replace_match(match: re.Match[str]) -> str:
        if match.group(1) is None:
            return match.group(0)
        raw_label = match.group(0)[1:-1]
        if raw_label in url_by_label:
            return f"[{match.group(0)}]({url_by_label[raw_label]})"
        # Also match zero-padded variants like [2:15] -> [02:15].
        seconds = _timestamp_label_to_seconds(raw_label)
        normalized = format_timestamp(seconds)
        if normalized in url_by_label:
            return f"[{match.group(0)}]({url_by_label[normalized]})"
        if all_same_video and primary_video_id:
            return f"[{match.group(0)}]({build_timestamp_url(primary_video_id, seconds)})"
        return match.group(0)

    return TIMESTAMP_PATTERN.sub(replace_match, answer_text)


def _inject_custom_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1120px;
        }
        .yt-card {
            border: 1px solid rgba(128, 128, 128, 0.28);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
            background: rgba(128, 128, 128, 0.05);
        }
        .yt-meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
            margin-bottom: 0.55rem;
        }
        .yt-badge {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 600;
            border: 1px solid rgba(128, 128, 128, 0.30);
            background: rgba(128, 128, 128, 0.10);
        }
        .yt-badge-time {
            border-color: rgba(56, 139, 253, 0.45);
            background: rgba(56, 139, 253, 0.14);
        }
        .yt-excerpt {
            line-height: 1.55;
            font-size: 0.96rem;
            margin-top: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _clear_search_state() -> None:
    st.session_state.retrieved_chunks = []
    st.session_state.generated_answer = None
    st.session_state.llm_warning = None
    st.session_state.search_executed = False
    st.session_state.chat_history = []
    st.session_state.quiz_result = None
    st.session_state.player_start_time = 0
    st.session_state.player_autoplay = False
    st.session_state.scroll_to_player = False


def _jump_to_timestamp(
    video_id: str, start_seconds: float, video_title: Optional[str] = None
) -> None:
    """Point the embedded video player at start_seconds, scroll to it, and rerun."""
    if video_id and video_id != st.session_state.active_video_id:
        st.session_state.active_video_id = video_id
        st.session_state.active_video_url = build_video_url(video_id)
        if video_title:
            st.session_state.active_video_title = video_title
    st.session_state.player_start_time = max(0, int(start_seconds))
    st.session_state.player_autoplay = True
    st.session_state.scroll_to_player = True
    st.rerun()


def _init_session_state() -> None:
    defaults = {
        "active_video_id": None,
        "active_video_title": None,
        "active_video_url": None,
        "last_ingestion": None,
        "last_question": "",
        "retrieved_chunks": [],
        "generated_answer": None,
        "llm_warning": None,
        "search_executed": False,
        "chat_history": [],
        "quiz_result": None,
        "player_start_time": 0,
        "player_autoplay": False,
        "scroll_to_player": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_sidebar(
    settings: Settings, vector_store: QdrantVectorStore
) -> tuple[str, int, float, bool, List[Dict[str, object]]]:
    st.sidebar.header("Configuration")

    api_key_input = st.sidebar.text_input(
        "Gemini API Key",
        type="password",
        value="",
        placeholder="Leave blank to use .env key",
        help=(
            "Optional session override. Leave empty to use GEMINI_API_KEY "
            "from .env on the backend without displaying it here."
        ),
    )

    st.sidebar.divider()
    st.sidebar.subheader("Indexed Videos")
    indexed_videos: List[Dict[str, object]] = []
    qdrant_ok = True
    try:
        indexed_videos = vector_store.list_indexed_videos()
    except VectorStoreConnectionError as exc:
        qdrant_ok = False
        st.sidebar.error(f"Qdrant unavailable: {exc}")

    if qdrant_ok:
        if not indexed_videos:
            st.sidebar.caption("No videos indexed yet.")
        else:
            options = {
                str(v["video_id"]): f"{v['video_title']} ({v['chunk_count']} chunks)"
                for v in indexed_videos
            }
            video_ids = list(options.keys())
            current_index = 0
            if st.session_state.active_video_id in video_ids:
                current_index = video_ids.index(st.session_state.active_video_id)

            selected_id = st.sidebar.selectbox(
                "Select Active Video",
                options=video_ids,
                index=current_index,
                format_func=lambda vid: options[vid],
            )
            if selected_id and selected_id != st.session_state.active_video_id:
                selected_meta = next(
                    (v for v in indexed_videos if v["video_id"] == selected_id), None
                )
                if selected_meta:
                    st.session_state.active_video_id = str(selected_meta["video_id"])
                    st.session_state.active_video_title = str(
                        selected_meta["video_title"]
                    )
                    st.session_state.active_video_url = build_video_url(selected_id)
                    _clear_search_state()

    st.sidebar.divider()
    with st.sidebar.expander("Advanced", expanded=False):
        top_k = st.slider(
            "Top-K Chunks",
            min_value=1,
            max_value=10,
            value=max(1, min(10, settings.top_k)),
            help="Maximum number of transcript chunks to retrieve.",
        )
        min_score = st.slider(
            "Min Similarity Score",
            min_value=0.0,
            max_value=0.95,
            value=max(0.0, min(0.95, settings.min_similarity_score)),
            step=0.05,
            help="Filter out low-relevance chunks below this cosine similarity threshold.",
        )
        search_active_only = st.toggle(
            "Search active video only",
            value=True,
            help="Disable to search across all videos stored in Qdrant.",
        )
        st.divider()
        target = (
            settings.qdrant_url
            if vector_store.mode == "server"
            else settings.qdrant_path
        )
        st.caption(
            f"**Qdrant:** `{vector_store.mode}` mode "
            f"({'connected' if qdrant_ok else 'error'})\n\n"
            f"**Location:** `{target}`\n\n"
            f"**Collection:** `{settings.qdrant_collection}`\n\n"
            f"**Embeddings:** `{settings.embedding_model}`\n\n"
            f"**LLM:** `{settings.gemini_model}`\n\n"
            f"**SQLite:** `{settings.sqlite_path}`"
        )

    resolved_api_key = api_key_input.strip() or settings.gemini_api_key
    return resolved_api_key, top_k, min_score, search_active_only, indexed_videos


def _render_video_input_section(
    settings: Settings,
    embedding_model: EmbeddingModel,
    vector_store: QdrantVectorStore,
) -> None:
    st.header("1. Video Input")

    with st.form("video_input_form", clear_on_submit=False):
        url_col, btn_col = st.columns([4, 1])
        with url_col:
            youtube_url = st.text_input(
                "YouTube Video URL",
                placeholder="https://www.youtube.com/watch?v=...",
                label_visibility="collapsed",
            )
        with btn_col:
            process_clicked = st.form_submit_button(
                "Process Video",
                type="primary",
                use_container_width=True,
            )

    if process_clicked:
        status_box = st.empty()
        progress_bar = st.progress(0.0)

        def on_progress(message: str, fraction: float) -> None:
            status_box.info(message)
            progress_bar.progress(fraction)

        try:
            result: IngestionResult = ingest_video(
                url_or_id=youtube_url,
                embedding_model=embedding_model,
                vector_store=vector_store,
                chunk_size_words=settings.chunk_size_words,
                chunk_overlap_words=settings.chunk_overlap_words,
                preferred_languages=settings.transcript_languages,
                progress_callback=on_progress,
            )
            st.session_state.active_video_id = result.video_id
            st.session_state.active_video_title = result.video_title
            st.session_state.active_video_url = result.video_url
            st.session_state.last_ingestion = result
            _clear_search_state()

            status_box.success(
                f"Successfully processed **{result.video_title}** "
                f"({result.chunk_count} chunks indexed in Qdrant)."
            )
        except (
            TranscriptExtractionError,
            EmbeddingError,
            VectorStoreError,
            ValueError,
        ) as exc:
            progress_bar.empty()
            status_box.error(f"Error processing video: {exc}")
        except Exception as exc:
            progress_bar.empty()
            status_box.error(f"Unexpected error while processing video: {exc}")

    # Display active video information.
    if st.session_state.active_video_id:
        st.subheader(st.session_state.active_video_title or "Active Video")
        last_ing: Optional[IngestionResult] = st.session_state.last_ingestion
        if last_ing and last_ing.video_id == st.session_state.active_video_id:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Video ID", last_ing.video_id)
            col2.metric("Duration", format_timestamp(last_ing.total_duration))
            col3.metric("Chunks Stored", last_ing.chunk_count)
            lang_label = last_ing.language or "unknown"
            caption_type = "auto" if last_ing.is_generated else "manual"
            col4.metric("Captions", f"{lang_label} ({caption_type})")
        else:
            st.caption(
                f"Video ID: `{st.session_state.active_video_id}` · "
                f"[Open on YouTube]({st.session_state.active_video_url})"
            )

        st.markdown('<div id="video-player-top"></div>', unsafe_allow_html=True)
        if st.session_state.player_start_time > 0:
            st.caption(
                f"Playing from `{format_timestamp(st.session_state.player_start_time)}`"
            )
        st.video(
            st.session_state.active_video_url,
            start_time=st.session_state.player_start_time,
            autoplay=st.session_state.player_autoplay,
        )
        if st.session_state.scroll_to_player:
            st.session_state.scroll_to_player = False
            # shortcut: uses same-origin parent scrollIntoView; Streamlit has no built-in scroll API.
            components.html(
                "<script>"
                "const el = window.parent.document.getElementById('video-player-top');"
                "if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'});"
                "</script>",
                height=0,
            )


def _render_question_input_section(
    settings: Settings,
    embedding_model: EmbeddingModel,
    vector_store: QdrantVectorStore,
    api_key: str,
    top_k: int,
    min_score: float,
    search_active_only: bool,
    indexed_videos: List[Dict[str, object]],
) -> None:
    st.divider()
    st.header("2. Question Input")

    if not indexed_videos and not st.session_state.active_video_id:
        st.info("Process a YouTube video above to start asking questions.")

    with st.form("question_form", clear_on_submit=False):
        q_col, s_col = st.columns([4, 1])
        with q_col:
            question = st.text_input(
                "Ask a question about the video",
                value=st.session_state.last_question,
                placeholder="e.g., How does the speaker explain vector indexing?",
                label_visibility="collapsed",
            )
        with s_col:
            search_clicked = st.form_submit_button(
                "Search",
                type="primary",
                use_container_width=True,
            )

    if search_clicked:
        cleaned_question = question.strip()
        st.session_state.last_question = cleaned_question
        st.session_state.retrieved_chunks = []
        st.session_state.generated_answer = None
        st.session_state.llm_warning = None

        if not cleaned_question:
            st.session_state.search_executed = False
            st.warning("Please enter a question before clicking Search.")
            return

        if not indexed_videos and not st.session_state.active_video_id:
            st.session_state.search_executed = False
            st.warning(
                "No video transcripts are indexed yet. Process a YouTube video first."
            )
            return

        target_video_id = (
            st.session_state.active_video_id if search_active_only else None
        )
        if search_active_only and not target_video_id:
            st.session_state.search_executed = False
            st.warning(
                "No active video is selected. Process or select a video, or disable "
                "'Search active video only' in the sidebar."
            )
            return

        st.session_state.search_executed = True

        with st.spinner("Searching relevant transcript segments..."):
            try:
                # Include the previous question in retrieval so follow-ups resolve pronouns.
                retrieval_query = cleaned_question
                if st.session_state.chat_history:
                    prev_q = st.session_state.chat_history[-1][0]
                    retrieval_query = f"{prev_q} {cleaned_question}"
                chunks = retrieve_relevant_chunks(
                    question=retrieval_query,
                    embedding_model=embedding_model,
                    vector_store=vector_store,
                    top_k=top_k,
                    video_id=target_video_id,
                    min_score=min_score if min_score > 0.0 else None,
                )
                st.session_state.retrieved_chunks = chunks
            except (EmbeddingError, VectorStoreError, RetrievalError) as exc:
                st.error(f"Search Error: {exc}")
                return
            except Exception as exc:
                st.error(f"Unexpected error during retrieval: {exc}")
                return

        if st.session_state.retrieved_chunks:
            with st.spinner("Generating concise answer from retrieved context..."):
                try:
                    answer_obj = generate_answer(
                        question=cleaned_question,
                        chunks=st.session_state.retrieved_chunks,
                        api_key=api_key,
                        model=settings.gemini_model,
                        chat_history=st.session_state.chat_history,
                    )
                    st.session_state.generated_answer = answer_obj
                    st.session_state.chat_history = (
                        st.session_state.chat_history
                        + [(cleaned_question, answer_obj.answer)]
                    )[-10:]
                except LLMError as exc:
                    st.session_state.llm_warning = str(exc)
                except Exception as exc:
                    st.session_state.llm_warning = (
                        f"Unexpected error generating answer: {exc}"
                    )

    if st.session_state.chat_history:
        if st.button("New chat", help="Clear recent follow-up conversation history."):
            st.session_state.chat_history = []
            st.rerun()


def _render_results_section() -> None:
    st.divider()
    st.header("4. Transcript Excerpts")

    chunks: List[RetrievedChunk] = st.session_state.retrieved_chunks
    if not st.session_state.search_executed:
        st.caption("Relevant transcript excerpts with jump-to-timestamp buttons will appear here.")
        return

    if not chunks:
        st.info(
            "No relevant transcript chunks matched your question above the current "
            "similarity threshold. Try rephrasing your question or lowering "
            "'Min Similarity Score' under **Advanced** in the sidebar."
        )
        return

    st.caption(f"Showing top {len(chunks)} matching transcript segment(s).")

    for rank, chunk in enumerate(chunks, start=1):
        start_fmt = format_timestamp(chunk.start)
        end_fmt = format_timestamp(chunk.end)
        safe_title = html.escape(chunk.video_title)
        safe_text = html.escape(chunk.text)

        st.markdown(
            f"""
            <div class="yt-card">
                <div class="yt-meta-row">
                    <span class="yt-badge">#{rank}</span>
                    <span class="yt-badge yt-badge-time">⏱ {start_fmt} – {end_fmt}</span>
                    <span class="yt-badge">{safe_title}</span>
                </div>
                <div class="yt-excerpt">{safe_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        btn_col, link_col = st.columns([1.4, 3.6])
        with btn_col:
            if st.button(
                f"▶ Play at {start_fmt}",
                key=f"jump_excerpt_{rank}_{chunk.video_id}_{int(chunk.start)}",
                use_container_width=True,
            ):
                _jump_to_timestamp(chunk.video_id, chunk.start, chunk.video_title)
        with link_col:
            st.caption(
                f"Start: `{start_fmt}` · End: `{end_fmt}` · "
                f"[Open on YouTube]({chunk.timestamp_url})"
            )

    with st.expander("Advanced", expanded=False):
        st.markdown("**Similarity Scores**")
        for rank, chunk in enumerate(chunks, start=1):
            st.caption(
                f"#{rank} `{format_timestamp(chunk.start)}` — "
                f"Similarity: `{chunk.score:.3f}` ({chunk.video_title})"
            )


def _render_generated_answer_section() -> None:
    st.divider()
    st.header("3. Answer")

    chunks: List[RetrievedChunk] = st.session_state.retrieved_chunks
    answer_obj: Optional[GeneratedAnswer] = st.session_state.generated_answer
    llm_warning: Optional[str] = st.session_state.llm_warning

    if not st.session_state.search_executed:
        st.caption(
            "An answer grounded in the transcript will appear here first, "
            "with matching excerpts directly below."
        )
        return

    if llm_warning:
        st.warning(llm_warning)
        if chunks:
            st.caption(
                "You can still review the transcript excerpts below and jump to any timestamp."
            )
        return

    if not chunks:
        st.info("The answer could not be found in the video transcript.")
        return

    if answer_obj is None:
        return

    linked_answer = _linkify_answer_timestamps(answer_obj.answer, answer_obj.sources)

    with st.container(border=True):
        st.markdown(linked_answer)

    if answer_obj.sources:
        st.markdown("**Jump to Referenced Segments**")
        max_cols = min(len(answer_obj.sources), 4)
        cols = st.columns(max_cols)
        for idx, chunk in enumerate(answer_obj.sources):
            col = cols[idx % max_cols]
            start_fmt = format_timestamp(chunk.start)
            end_fmt = format_timestamp(chunk.end)
            with col:
                if st.button(
                    f"▶ {start_fmt} – {end_fmt}",
                    key=f"jump_src_{idx}_{chunk.video_id}_{int(chunk.start)}",
                    use_container_width=True,
                ):
                    _jump_to_timestamp(chunk.video_id, chunk.start, chunk.video_title)


    if len(st.session_state.chat_history) > 1:
        with st.expander("Recent conversation", expanded=False):
            for turn_q, turn_a in st.session_state.chat_history[:-1]:
                st.markdown(f"**Q:** {turn_q}")
                st.markdown(turn_a)
                st.divider()


def _render_summary_tab(
    settings: Settings,
    vector_store: QdrantVectorStore,
    revision_store: RevisionStore,
    api_key: str,
    video_id: str,
    video_title: str,
) -> None:
    saved = revision_store.get_summary(video_id)
    btn_label = "Regenerate Summary & Chapters" if saved else "Generate Summary & Chapters"
    if st.button(btn_label, key=f"gen_summary_{video_id}"):
        with st.spinner("Summarizing the full video transcript..."):
            try:
                chunks = vector_store.get_video_chunks(video_id)
                result = generate_summary_and_chapters(
                    chunks=chunks, api_key=api_key, model=settings.gemini_model
                )
                revision_store.save_summary(
                    video_id=video_id,
                    video_title=video_title,
                    summary=str(result["summary"]),
                    chapters=result["chapters"],  # type: ignore[arg-type]
                )
                saved = revision_store.get_summary(video_id)
            except (LLMError, VectorStoreError) as exc:
                st.error(str(exc))

    if not saved:
        st.caption("Click **Generate Summary & Chapters** to summarize this video.")
        return

    st.markdown(saved["summary"])
    chapters = saved["chapters"]
    if chapters:
        st.markdown("**Chapters**")
        for idx, ch in enumerate(chapters):
            start_s = int(ch["start_seconds"])
            ts_label = format_timestamp(start_s)
            btn_col, txt_col = st.columns([1, 5])
            if btn_col.button(f"▶ {ts_label}", key=f"jump_ch_{video_id}_{idx}"):
                _jump_to_timestamp(video_id, start_s, video_title)
            txt_col.markdown(f"**{ch['title']}** — {ch['summary']}")
    st.caption(f"Saved {saved['updated_at']}")


def _render_quiz_tab(
    settings: Settings,
    vector_store: QdrantVectorStore,
    revision_store: RevisionStore,
    api_key: str,
    video_id: str,
    video_title: str,
) -> None:
    col1, col2, col3 = st.columns([1, 1, 2])
    num_q = col1.number_input("Questions", min_value=2, max_value=10, value=5, key="num_q")
    num_f = col2.number_input("Flashcards", min_value=2, max_value=10, value=5, key="num_f")
    with col3:
        st.write("")
        if st.button("Generate Quiz & Flashcards", key=f"gen_quiz_{video_id}"):
            with st.spinner("Creating quiz questions and flashcards..."):
                try:
                    chunks = vector_store.get_video_chunks(video_id)
                    quiz_data = generate_quiz_and_flashcards(
                        chunks=chunks,
                        api_key=api_key,
                        model=settings.gemini_model,
                        num_questions=int(num_q),
                        num_flashcards=int(num_f),
                    )
                    revision_store.save_quiz(
                        video_id=video_id,
                        video_title=video_title,
                        questions=quiz_data["questions"],
                        flashcards=quiz_data["flashcards"],
                    )
                    st.session_state.quiz_result = None
                except (LLMError, VectorStoreError) as exc:
                    st.error(str(exc))

    quiz = revision_store.get_latest_quiz(video_id)
    scores = revision_store.list_scores(video_id)
    if scores:
        latest = scores[0]
        st.caption(
            f"Latest score: **{latest['score']}/{latest['total']}** "
            f"({len(scores)} attempt(s) saved)"
        )

    if not quiz:
        st.caption("Click **Generate Quiz & Flashcards** to create a study set.")
        return

    quiz_id = int(quiz["id"])
    questions = quiz["questions"]
    if questions:
        st.subheader("Quiz")
        with st.form(f"quiz_form_{quiz_id}"):
            answers: List[Optional[int]] = []
            for idx, q in enumerate(questions):
                opts = q["options"]
                choice = st.radio(
                    f"{idx + 1}. {q['question']}",
                    options=list(range(len(opts))),
                    format_func=lambda i, o=opts: o[i],
                    index=None,
                    key=f"q_{quiz_id}_{idx}",
                )
                answers.append(choice)
            submitted = st.form_submit_button("Check Answers", type="primary")

        if submitted:
            unanswered = [idx + 1 for idx, choice in enumerate(answers) if choice is None]
            if unanswered:
                missing = ", ".join(f"Q{n}" for n in unanswered)
                st.warning(
                    f"Please answer every question before checking your answers "
                    f"(unanswered: {missing})."
                )
            else:
                correct_count = 0
                details: List[Dict[str, object]] = []
                for idx, (q, choice) in enumerate(zip(questions, answers)):
                    expected = int(q["answer_index"])
                    is_correct = choice == expected
                    if is_correct:
                        correct_count += 1
                    else:
                        revision_store.record_wrong_answer(
                            video_id=video_id,
                            video_title=video_title,
                            item_key=f"quiz:{quiz_id}:{idx}",
                            kind="quiz",
                            question=str(q["question"]),
                            answer=str(q["options"][expected]),
                            explanation=str(q.get("explanation", "")),
                            timestamp_seconds=int(q.get("timestamp_seconds", 0)),
                        )
                    details.append(
                        {
                            "correct": is_correct,
                            "expected": str(q["options"][expected]),
                            "explanation": str(q.get("explanation", "")),
                            "timestamp_seconds": int(q.get("timestamp_seconds", 0)),
                        }
                    )
                revision_store.save_score(quiz_id, video_id, correct_count, len(questions))
                st.session_state.quiz_result = {
                    "quiz_id": quiz_id,
                    "score": correct_count,
                    "total": len(questions),
                    "details": details,
                }

        res = st.session_state.quiz_result
        if res and res["quiz_id"] == quiz_id:
            st.success(f"Score: {res['score']}/{res['total']} (saved)")
            for idx, d in enumerate(res["details"]):
                ts_s = int(d["timestamp_seconds"])
                ts_label = format_timestamp(ts_s)
                txt_col, btn_col = st.columns([5, 1])
                if d["correct"]:
                    txt_col.markdown(f"✅ **Q{idx + 1}** correct — {d['explanation']}")
                else:
                    txt_col.markdown(
                        f"❌ **Q{idx + 1}** answer: **{d['expected']}** "
                        f"— {d['explanation']} *(added to Revise again for tomorrow)*"
                    )
                if btn_col.button(f"▶ {ts_label}", key=f"jump_q_{quiz_id}_{idx}"):
                    _jump_to_timestamp(video_id, ts_s, video_title)

    flashcards = quiz["flashcards"]
    if flashcards:
        st.subheader("Flashcards")
        for idx, card in enumerate(flashcards):
            ts_s = int(card.get("timestamp_seconds", 0))
            ts_label = format_timestamp(ts_s)
            with st.expander(f"Card {idx + 1}: {card['front']}", expanded=False):
                st.markdown(card["back"])
                c_jump, c_ok, c_miss = st.columns(3)
                if c_jump.button(f"▶ Play at {ts_label}", key=f"jump_fc_{quiz_id}_{idx}"):
                    _jump_to_timestamp(video_id, ts_s, video_title)
                if c_ok.button("Got it", key=f"fc_ok_{quiz_id}_{idx}"):
                    st.toast("Marked as known.")
                if c_miss.button("Need review", key=f"fc_miss_{quiz_id}_{idx}"):
                    due = revision_store.record_wrong_answer(
                        video_id=video_id,
                        video_title=video_title,
                        item_key=f"flashcard:{quiz_id}:{idx}",
                        kind="flashcard",
                        question=str(card["front"]),
                        answer=str(card["back"]),
                        explanation="",
                        timestamp_seconds=ts_s,
                    )
                    st.toast(f"Added to Revise again (due {due}).")


def _render_revise_tab(revision_store: RevisionStore, active_video_id: Optional[str]) -> None:
    only_active = st.toggle(
        "Active video only",
        value=False,
        key="revise_active_only",
        disabled=active_video_id is None,
    )
    filter_vid = active_video_id if only_active else None
    due_items = revision_store.list_due_items(video_id=filter_vid)
    all_items = revision_store.list_all_revise_items(video_id=filter_vid)

    if not due_items:
        st.info("Nothing due for revision today.")
    else:
        for item in due_items:
            item_id = int(item["id"])
            step = int(item["step"])
            stage_days = REVIEW_INTERVALS_DAYS[min(step, len(REVIEW_INTERVALS_DAYS) - 1)]
            ts_s = int(item["timestamp_seconds"])
            with st.container(border=True):
                st.caption(
                    f"{item['kind'].title()} · {item['video_title']} · "
                    f"{stage_days}-day review"
                )
                st.markdown(f"**{item['question']}**")
                with st.expander("Show answer", expanded=False):
                    st.markdown(str(item["answer"]))
                    if item["explanation"]:
                        st.caption(str(item["explanation"]))
                c_jump, c_yes, c_no = st.columns(3)
                if c_jump.button(
                    f"▶ {format_timestamp(ts_s)}", key=f"jump_rev_{item_id}"
                ):
                    _jump_to_timestamp(
                        str(item["video_id"]), ts_s, str(item["video_title"])
                    )
                if c_yes.button("Got it", key=f"rev_ok_{item_id}"):
                    next_due = revision_store.review_item(item_id, correct=True)
                    st.toast(
                        f"Scheduled for {next_due}." if next_due else "Mastered and removed!"
                    )
                    st.rerun()
                if c_no.button("Missed it", key=f"rev_no_{item_id}"):
                    next_due = revision_store.review_item(item_id, correct=False)
                    st.toast(f"Reset to come back on {next_due}.")
                    st.rerun()

    upcoming = [i for i in all_items if i["id"] not in {d["id"] for d in due_items}]
    if upcoming:
        with st.expander(f"Upcoming ({len(upcoming)})", expanded=False):
            for item in upcoming:
                st.caption(
                    f"Due `{item['due_date']}` — {item['video_title']}: {item['question']}"
                )


def _render_notes_tab(revision_store: RevisionStore, video_id: str) -> None:
    note_key = f"notes_{video_id}"
    content = st.text_area(
        "Personal notes for this video",
        value=revision_store.get_note(video_id),
        height=180,
        key=note_key,
        placeholder="Write key takeaways or questions to revisit...",
    )
    if st.button("Save Notes", key=f"save_notes_{video_id}", type="primary"):
        revision_store.save_note(video_id, content)
        st.success("Notes saved.")


def _render_revision_section(
    settings: Settings,
    vector_store: QdrantVectorStore,
    revision_store: RevisionStore,
    api_key: str,
) -> None:
    st.divider()
    st.header("5. Study & Revision")

    video_id = st.session_state.active_video_id
    video_title = st.session_state.active_video_title or "Active Video"
    tab_summary, tab_quiz, tab_revise, tab_notes = st.tabs(
        ["Summary & Chapters", "Quiz & Flashcards", "Revise again", "Notes"]
    )

    with tab_summary:
        if video_id:
            _render_summary_tab(
                settings, vector_store, revision_store, api_key, video_id, video_title
            )
        else:
            st.info("Process or select a video to generate its summary and chapters.")

    with tab_quiz:
        if video_id:
            _render_quiz_tab(
                settings, vector_store, revision_store, api_key, video_id, video_title
            )
        else:
            st.info("Process or select a video to generate a quiz and flashcards.")

    with tab_revise:
        _render_revise_tab(revision_store, video_id)

    with tab_notes:
        if video_id:
            _render_notes_tab(revision_store, video_id)
        else:
            st.info("Process or select a video to save notes for it.")


def main() -> None:
    st.set_page_config(
        page_title="YouTube Timestamp RAG",
        page_icon="🎬",
        layout="wide",
    )
    _inject_custom_styles()
    _init_session_state()

    settings = get_settings()
    embedding_model = get_embedding_model(settings.embedding_model)
    vector_store = get_vector_store(
        collection_name=settings.qdrant_collection,
        mode=settings.qdrant_mode,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        path=settings.qdrant_path,
        timeout=settings.qdrant_timeout,
        hnsw_m=settings.hnsw_m,
        hnsw_ef_construct=settings.hnsw_ef_construct,
        hnsw_search_ef=settings.hnsw_search_ef,
    )
    revision_store = get_revision_store(settings.sqlite_path)

    api_key, top_k, min_score, search_active_only, indexed_videos = _render_sidebar(
        settings, vector_store
    )

    st.title("YouTube Timestamp-Based RAG")
    st.markdown(
        "Submit a YouTube video URL, ask questions about its content, and jump "
        "straight to the exact timestamp where each answer is discussed."
    )

    _render_video_input_section(settings, embedding_model, vector_store)
    _render_question_input_section(
        settings=settings,
        embedding_model=embedding_model,
        vector_store=vector_store,
        api_key=api_key,
        top_k=top_k,
        min_score=min_score,
        search_active_only=search_active_only,
        indexed_videos=indexed_videos,
    )
    _render_generated_answer_section()
    _render_results_section()
    _render_revision_section(settings, vector_store, revision_store, api_key)


if __name__ == "__main__":
    main()
