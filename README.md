# YouTube Timestamp-Based RAG Application

A Retrieval-Augmented Generation (RAG) application built with Python, Streamlit, Sentence Transformers, Qdrant (HNSW + Cosine Similarity), `youtube-transcript-api`, and the Google Gemini API.

Submit a YouTube URL, ask natural-language questions about the video, receive grounded answers with timestamp citations, and click straight into the exact second in the video where each topic is discussed.

## Architecture

```text
youtube-rag/
├── app.py              # Streamlit frontend (4 sections + sidebar controls)
├── ingestion.py        # End-to-end video ingestion orchestrator
├── transcript.py       # URL parsing, oEmbed title lookup, transcript extraction & timestamps
├── chunking.py         # Overlapping sentence-aware chunking with start/end preservation
├── embeddings.py       # Sentence Transformers normalized embedding generator
├── vector_store.py     # Qdrant client (Cosine distance, HNSW index, payload metadata)
├── retrieval.py        # Top-K semantic retrieval pipeline
├── llm.py              # Gemini grounded answer generation with timestamp citations
├── config.py           # Environment variable configuration
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── README.md           # Documentation
```

### Pipeline Overview

1. **Ingestion (`ingestion.py`)**
   - Extracts the video ID, title (via YouTube oEmbed), and timestamped captions using `youtube-transcript-api`.
   - Cleans HTML entities and caption artifacts (`[Music]`, `[Applause]`, extra whitespace).
   - Groups segments into overlapping word-bounded chunks while preserving exact `start` and `end` timestamps.
   - Embeds every chunk using Sentence Transformers (`all-MiniLM-L6-v2` by default) with L2 normalization.
   - Ensures the Qdrant collection exists with Cosine distance and HNSW indexing (never deletes/recreates existing collections) and upserts each chunk point with metadata payload (`video_id`, `video_title`, `text`, `start`, `end`, `chunk_index`).

2. **Retrieval (`retrieval.py`)**
   - Encodes the user's question with the same Sentence Transformers model.
   - Runs Top-K cosine similarity search in Qdrant (exact search in local disk mode; HNSW with configurable `hnsw_ef` in server mode).
   - Builds clickable YouTube links formatted as `https://www.youtube.com/watch?v=VIDEO_ID&t=SECONDSs`.

3. **Answer Generation (`llm.py`)**
   - Passes only the retrieved transcript excerpts and the question to the Gemini API.
   - Instructs the model to cite timestamps inline and explicitly state when the answer is not present in the video.

## Prerequisites

- Python 3.10+ (tested on Python 3.14; Python 3.11–3.13 recommended for prebuilt PyTorch wheels)
- A Gemini API key for LLM answer generation (semantic search & timestamp links still work without it)
- Optional: Docker or Qdrant Cloud if you want to run Qdrant in server mode. By default, the app uses Qdrant's persistent local disk storage (`./qdrant_data`), so no external server is required to get started.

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

3. Install dependencies:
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

5. Add your Gemini API key to `.env`:
   ```env
   GEMINI_API_KEY=AIza...
   ```

### Optional: Run Qdrant Server with Docker

To use a standalone Qdrant server instead of local persistent storage:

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

1. Paste a YouTube video URL in **Section 1: Video Input** and click **Process Video**.
2. Enter a question about the video in **Section 2: Question Input** and click **Search**.
3. Review matching excerpts, similarity scores, and timestamps in **Section 3: Results**, and click **Watch at MM:SS** to jump directly to that moment on YouTube.
4. Read the concise, grounded summary in **Section 4: Generated Answer** with clickable timestamp links.

## Error Handling

The application gracefully handles and reports:
- Invalid or malformed YouTube URLs
- Unavailable videos or videos without captions / disabled transcripts
- YouTube rate-limit or blocked requests
- Empty user questions
- Qdrant connection failures and vector dimension mismatches
- Missing or invalid Gemini API keys
- Gemini API rate limits or network errors
- Empty retrieval results
