"""Streamlit frontend for the YouTube Timestamp-Based RAG Application."""

from __future__ import annotations

import html
import re
from typing import Dict, List, Optional

import streamlit as st

from config import Settings, get_settings
from embeddings import EmbeddingError, EmbeddingModel
from ingestion import IngestionResult, ingest_video
from llm import GeneratedAnswer, LLMError, generate_answer
from retrieval import RetrievalError, retrieve_relevant_chunks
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
        .yt-badge-score {
            border-color: rgba(46, 160, 67, 0.45);
            background: rgba(46, 160, 67, 0.14);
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
    st.sidebar.subheader("Retrieval Settings")
    top_k = st.sidebar.slider(
        "Top-K Chunks",
        min_value=1,
        max_value=10,
        value=max(1, min(10, settings.top_k)),
        help="Maximum number of transcript chunks to retrieve.",
    )
    min_score = st.sidebar.slider(
        "Min Similarity Score",
        min_value=0.0,
        max_value=0.95,
        value=max(0.0, min(0.95, settings.min_similarity_score)),
        step=0.05,
        help="Filter out low-relevance chunks below this cosine similarity threshold.",
    )
    search_active_only = st.sidebar.toggle(
        "Search active video only",
        value=True,
        help="Disable to search across all videos stored in Qdrant.",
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
    st.sidebar.subheader("System Status")
    target = (
        settings.qdrant_url
        if vector_store.mode == "server"
        else settings.qdrant_path
    )
    st.sidebar.caption(
        f"**Qdrant:** `{vector_store.mode}` mode "
        f"({'connected' if qdrant_ok else 'error'})\n\n"
        f"**Location:** `{target}`\n\n"
        f"**Collection:** `{settings.qdrant_collection}`\n\n"
        f"**Embeddings:** `{settings.embedding_model}`\n\n"
        f"**LLM:** `{settings.gemini_model}`"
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

        with st.expander("Preview Video", expanded=False):
            st.video(st.session_state.active_video_url)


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
                chunks = retrieve_relevant_chunks(
                    question=cleaned_question,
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
                    )
                    st.session_state.generated_answer = answer_obj
                except LLMError as exc:
                    st.session_state.llm_warning = str(exc)
                except Exception as exc:
                    st.session_state.llm_warning = (
                        f"Unexpected error generating answer: {exc}"
                    )


def _render_results_section() -> None:
    st.divider()
    st.header("3. Results")

    chunks: List[RetrievedChunk] = st.session_state.retrieved_chunks
    if not st.session_state.search_executed:
        st.caption("Relevant transcript excerpts with clickable timestamps will appear here.")
        return

    if not chunks:
        st.info(
            "No relevant transcript chunks matched your question above the current "
            "similarity threshold. Try rephrasing your question or lowering "
            "'Min Similarity Score' in the sidebar."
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
                    <span class="yt-badge yt-badge-score">Similarity: {chunk.score:.3f}</span>
                    <span class="yt-badge">{safe_title}</span>
                </div>
                <div class="yt-excerpt">{safe_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        btn_col, link_col = st.columns([1.4, 3.6])
        with btn_col:
            st.link_button(
                f"▶ Watch at {start_fmt}",
                url=chunk.timestamp_url,
                use_container_width=True,
            )
        with link_col:
            st.caption(
                f"Start: `{start_fmt}` ({int(chunk.start)}s) · "
                f"End: `{end_fmt}` ({int(chunk.end)}s) · "
                f"[Direct link]({chunk.timestamp_url})"
            )


def _render_generated_answer_section() -> None:
    st.divider()
    st.header("4. Generated Answer")

    chunks: List[RetrievedChunk] = st.session_state.retrieved_chunks
    answer_obj: Optional[GeneratedAnswer] = st.session_state.generated_answer
    llm_warning: Optional[str] = st.session_state.llm_warning

    if not st.session_state.search_executed:
        st.caption(
            "An LLM-generated answer grounded in the retrieved transcript context "
            "will appear here."
        )
        return

    if llm_warning:
        st.warning(llm_warning)
        if chunks:
            st.caption(
                "You can still review the retrieved transcript excerpts and click any "
                "**Watch at Timestamp** button above."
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

    st.caption(f"Generated using `{answer_obj.model}` from retrieved transcript context.")

    # Provide direct clickable timestamp links to the source segments used.
    if answer_obj.sources:
        st.markdown("**Referenced Video Segments**")
        max_cols = min(len(answer_obj.sources), 4)
        cols = st.columns(max_cols)
        for idx, chunk in enumerate(answer_obj.sources):
            col = cols[idx % max_cols]
            start_fmt = format_timestamp(chunk.start)
            end_fmt = format_timestamp(chunk.end)
            with col:
                st.link_button(
                    f"▶ {start_fmt} – {end_fmt}",
                    url=chunk.timestamp_url,
                    use_container_width=True,
                )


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
    _render_results_section()
    _render_generated_answer_section()


if __name__ == "__main__":
    main()
