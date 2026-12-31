# YouTube Video Revision App

A YouTube video revision and timestamp-based RAG app built with Python, Streamlit, Sentence Transformers (`intfloat/multilingual-e5-small`), Qdrant (Cosine Similarity), SQLite, `youtube-transcript-api`, and the Google Gemini API.

Submit a YouTube URL, watch it inside the app, ask follow-up questions with timestamp-linked answers, generate full-video summaries/chapters, study with quizzes and flashcards, save personal notes, and review missed items on a **1 / 3 / 7-day** spaced-repetition schedule.

## Architecture

```text
youtube-rag/
├── app.py              # Streamlit frontend (embedded player, Q&A, revision tabs, Advanced)
├── ingestion.py        # End-to-end video ingestion orchestrator
├── transcript.py       # URL parsing, oEmbed title lookup, transcript extraction & timestamps
├── chunking.py         # Overlapping sentence-aware chunking with start/end preservation
├── embeddings.py       # Sentence Transformers encoder (E5 passage:/query: prefixes, L2 norm)
├── vector_store.py     # Qdrant client (Cosine distance, HNSW in server mode, payload metadata)
├── retrieval.py        # Top-K semantic retrieval pipeline
├── llm.py              # Gemini Q&A, map-reduce summary/chapters, quiz & flashcard generation
├── storage.py          # SQLite persistence (summaries, quizzes, scores, notes, Revise again)
├── config.py           # Environment variable configuration
├── test_core.py        # Unit tests using fake API responses and in-memory stores
├── requirements.txt    # Pinned Python dependencies
├── .env.example        # Environment variable template
└── README.md           # Documentation
```

### Pipeline Overview

1. **Ingestion (`ingestion.py`)**
   - Extracts the video ID, title (via YouTube oEmbed), and timestamped captions using `youtube-transcript-api`.
   - Cleans HTML entities and caption artifacts (`[Music]`, `[Applause]`, extra whitespace).
   - Groups segments into overlapping word-bounded chunks while preserving exact `start` and `end` timestamps.
   - Embeds chunks using `intfloat/multilingual-e5-small` (prefixed with `"passage: "` and L2-normalized).
   - Upserts new points into `youtube_transcripts_v2` first, then removes stale points for that video so a failed write never deletes existing data.

2. **Retrieval & Follow-up Q&A (`retrieval.py`, `llm.py`)**
   - Encodes questions with `"query: "` prefix (folding the previous question into retrieval for follow-ups) and searches Qdrant (exact search in local disk mode; HNSW with configurable `hnsw_ef` in server mode).
   - Default `MIN_SIMILARITY_SCORE=0.75` matches E5's higher cosine similarity range.
   - Sends the retrieved excerpts and recent chat history (last 5 turns) to Gemini (`gemini-3.5-flash-lite` by default) for concise, timestamp-cited answers.

3. **Study & Revision (`llm.py`, `storage.py`)**
   - **Summary & Chapters**: Summarizes the full transcript (map-reduce in parts for long videos) with clickable chapter timestamps.
   - **Quiz & Flashcards**: Generates timestamp-linked MCQs and flashcards, saves attempts and scores to SQLite (`revision.db`).
   - **Revise again**: Wrong answers and missed flashcards return after **1, 3, and 7 days** (passing 7 days marks them mastered; missing resets to 1 day).
   - **Notes**: Saves personal notes per video in SQLite across restarts.

## Prerequisites

- Python 3.10+ (tested on Python 3.14; Python 3.11–3.13 recommended for prebuilt PyTorch wheels)
- A Gemini API key for answers, summaries, quizzes, and flashcards (semantic search & timestamp playback still work without it)
- Optional: Docker or Qdrant Cloud for server mode. By default, the app uses local disk storage (`./qdrant_data`) and SQLite (`./revision.db`).

## Installation

1. Navigate to the project directory:
   ```bash
   cd youtube-rag
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. Install pinned dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Create your `.env` file from `.env.example`:
   ```bash
   # Windows (PowerShell):
   Copy-Item .env.example .env
   # macOS / Linux:
   cp .env.example .env
   ```

5. Set your Gemini API key in `.env` (defaults to `GEMINI_MODEL=gemini-3.5-flash-lite`):
   ```env
   GEMINI_API_KEY=AIza...
   ```
   The sidebar API key box stays blank so `.env` keys are never pre-filled or displayed in the browser; leave it empty to use `.env` on the backend, or paste a temporary key for the current session.

### Optional: Run Qdrant Server with Docker

```bash
docker run -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

Then set in `.env`:

```env
QDRANT_MODE=server
QDRANT_URL=http://localhost:6333
```

## Running the App

```bash
streamlit run app.py
```

Open the URL displayed in the terminal (typically `http://localhost:8501`).

## Usage

1. Paste a YouTube URL in **1. Video Input** and click **Process Video**. The video embeds directly below the header.
2. Ask a question (or follow-up) in **2. Question Input**. **3. Answer** appears first, with **4. Transcript Excerpts** directly below.
3. Click any **▶** timestamp button (in answers, excerpts, chapters, quiz feedback, flashcards, or Revise again) to jump the in-app player to that second.
4. Use **5. Study & Revision** tabs (**Summary & Chapters**, **Quiz & Flashcards**, **Revise again**, **Notes**) for persistent revision.
5. Open the collapsed **Advanced** sections in the sidebar (retrieval sliders and system status) or below transcript excerpts (similarity scores).

## Running Tests

```bash
python -m unittest discover -p "test_core.py" -v
```

Tests cover URL parsing, transcript cleaning, chunking overlap, E5 prefixes, ingestion safety, answer generation and follow-up history, multi-part summarization, quiz/flashcard parsing, SQLite persistence, and 1/3/7-day revision scheduling using fake API responses and in-memory stores.

## Error Handling

The application gracefully handles and reports:
- Invalid or malformed YouTube URLs
- Unavailable videos or videos without captions / disabled transcripts
- YouTube rate-limit or blocked requests
- Empty user questions
- Qdrant connection failures and vector dimension mismatches
- Missing or invalid Gemini API keys
- Gemini API rate limits, quota limits, or malformed JSON responses
- Empty retrieval results
