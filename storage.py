"""SQLite persistence for video summaries, quizzes, scores, notes, and revision queue."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REVIEW_INTERVALS_DAYS = (1, 3, 7)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compute_next_review(
    current_step: int, correct: bool, today: Optional[date] = None
) -> Optional[tuple[int, str]]:
    """Compute the next (step, due_date_iso) for spaced repetition (1, 3, 7 days).

    Returns None when the item passes the final 7-day review and is mastered.
    """
    ref_day = today or date.today()
    if not correct:
        return 0, (ref_day + timedelta(days=REVIEW_INTERVALS_DAYS[0])).isoformat()
    next_step = current_step + 1
    if next_step >= len(REVIEW_INTERVALS_DAYS):
        return None
    return next_step, (ref_day + timedelta(days=REVIEW_INTERVALS_DAYS[next_step])).isoformat()


class RevisionStore:
    """Thread-safe SQLite store (opens a short-lived connection per operation)."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # Keep a single connection only for in-memory test databases.
        self._memory_conn = (
            sqlite3.connect(":memory:", check_same_thread=False)
            if db_path == ":memory:"
            else None
        )
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            self._memory_conn.row_factory = sqlite3.Row
            return self._memory_conn
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _run(self, fn):
        conn = self._connect()
        try:
            with conn:
                return fn(conn)
        finally:
            if self._memory_conn is None:
                conn.close()

    def _init_schema(self) -> None:
        def create(conn: sqlite3.Connection) -> None:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS summaries (
                    video_id TEXT PRIMARY KEY,
                    video_title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    chapters_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS quizzes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    video_title TEXT NOT NULL,
                    questions_json TEXT NOT NULL,
                    flashcards_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS quiz_scores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    quiz_id INTEGER NOT NULL REFERENCES quizzes(id),
                    video_id TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    total INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS notes (
                    video_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS revise_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    video_title TEXT NOT NULL,
                    item_key TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    timestamp_seconds INTEGER NOT NULL,
                    step INTEGER NOT NULL,
                    due_date TEXT NOT NULL,
                    UNIQUE(video_id, item_key)
                );
                """
            )

        self._run(create)

    def save_summary(
        self,
        video_id: str,
        video_title: str,
        summary: str,
        chapters: Sequence[Dict[str, object]],
    ) -> None:
        now = _utc_now_iso()
        chapters_json = json.dumps(list(chapters))

        def op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO summaries (video_id, video_title, summary, chapters_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    video_title = excluded.video_title,
                    summary = excluded.summary,
                    chapters_json = excluded.chapters_json,
                    updated_at = excluded.updated_at
                """,
                (video_id, video_title, summary, chapters_json, now),
            )

        self._run(op)

    def get_summary(self, video_id: str) -> Optional[Dict[str, object]]:
        def op(conn: sqlite3.Connection) -> Optional[Dict[str, object]]:
            row = conn.execute(
                "SELECT video_id, video_title, summary, chapters_json, updated_at "
                "FROM summaries WHERE video_id = ?",
                (video_id,),
            ).fetchone()
            if not row:
                return None
            return {
                "video_id": row["video_id"],
                "video_title": row["video_title"],
                "summary": row["summary"],
                "chapters": json.loads(row["chapters_json"]),
                "updated_at": row["updated_at"],
            }

        return self._run(op)

    def save_quiz(
        self,
        video_id: str,
        video_title: str,
        questions: Sequence[Dict[str, object]],
        flashcards: Sequence[Dict[str, object]],
    ) -> int:
        now = _utc_now_iso()
        q_json = json.dumps(list(questions))
        f_json = json.dumps(list(flashcards))

        def op(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                """
                INSERT INTO quizzes (video_id, video_title, questions_json, flashcards_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (video_id, video_title, q_json, f_json, now),
            )
            return int(cur.lastrowid)

        return self._run(op)

    def get_latest_quiz(self, video_id: str) -> Optional[Dict[str, object]]:
        def op(conn: sqlite3.Connection) -> Optional[Dict[str, object]]:
            row = conn.execute(
                """
                SELECT id, video_id, video_title, questions_json, flashcards_json, created_at
                FROM quizzes WHERE video_id = ? ORDER BY id DESC LIMIT 1
                """,
                (video_id,),
            ).fetchone()
            if not row:
                return None
            return {
                "id": int(row["id"]),
                "video_id": row["video_id"],
                "video_title": row["video_title"],
                "questions": json.loads(row["questions_json"]),
                "flashcards": json.loads(row["flashcards_json"]),
                "created_at": row["created_at"],
            }

        return self._run(op)

    def save_score(self, quiz_id: int, video_id: str, score: int, total: int) -> None:
        now = _utc_now_iso()

        def op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO quiz_scores (quiz_id, video_id, score, total, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (quiz_id, video_id, score, total, now),
            )

        self._run(op)

    def list_scores(self, video_id: str) -> List[Dict[str, object]]:
        def op(conn: sqlite3.Connection) -> List[Dict[str, object]]:
            rows = conn.execute(
                """
                SELECT id, quiz_id, video_id, score, total, created_at
                FROM quiz_scores WHERE video_id = ? ORDER BY id DESC LIMIT 20
                """,
                (video_id,),
            ).fetchall()
            return [dict(row) for row in rows]

        return self._run(op)

    def save_note(self, video_id: str, content: str) -> None:
        now = _utc_now_iso()

        def op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO notes (video_id, content, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    content = excluded.content,
                    updated_at = excluded.updated_at
                """,
                (video_id, content, now),
            )

        self._run(op)

    def get_note(self, video_id: str) -> str:
        def op(conn: sqlite3.Connection) -> str:
            row = conn.execute(
                "SELECT content FROM notes WHERE video_id = ?", (video_id,)
            ).fetchone()
            return str(row["content"]) if row else ""

        return self._run(op)

    def record_wrong_answer(
        self,
        video_id: str,
        video_title: str,
        item_key: str,
        kind: str,
        question: str,
        answer: str,
        explanation: str,
        timestamp_seconds: int,
        today: Optional[date] = None,
    ) -> str:
        """Queue or reset an item to come back after 1 day."""
        step, due_date = compute_next_review(0, correct=False, today=today)

        def op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO revise_items (
                    video_id, video_title, item_key, kind, question, answer,
                    explanation, timestamp_seconds, step, due_date
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id, item_key) DO UPDATE SET
                    video_title = excluded.video_title,
                    question = excluded.question,
                    answer = excluded.answer,
                    explanation = excluded.explanation,
                    timestamp_seconds = excluded.timestamp_seconds,
                    step = excluded.step,
                    due_date = excluded.due_date
                """,
                (
                    video_id,
                    video_title,
                    item_key,
                    kind,
                    question,
                    answer,
                    explanation,
                    max(0, int(timestamp_seconds)),
                    step,
                    due_date,
                ),
            )

        self._run(op)
        return due_date

    def review_item(
        self, item_id: int, correct: bool, today: Optional[date] = None
    ) -> Optional[str]:
        """Advance an item (1 -> 3 -> 7 days -> mastered) or reset it to 1 day."""

        def op(conn: sqlite3.Connection) -> Optional[str]:
            row = conn.execute(
                "SELECT step FROM revise_items WHERE id = ?", (item_id,)
            ).fetchone()
            if not row:
                return None
            next_state = compute_next_review(int(row["step"]), correct=correct, today=today)
            if next_state is None:
                conn.execute("DELETE FROM revise_items WHERE id = ?", (item_id,))
                return None
            next_step, due_date = next_state
            conn.execute(
                "UPDATE revise_items SET step = ?, due_date = ? WHERE id = ?",
                (next_step, due_date, item_id),
            )
            return due_date

        return self._run(op)

    def list_due_items(
        self, today: Optional[date] = None, video_id: Optional[str] = None
    ) -> List[Dict[str, object]]:
        cutoff = (today or date.today()).isoformat()

        def op(conn: sqlite3.Connection) -> List[Dict[str, object]]:
            if video_id:
                rows = conn.execute(
                    """
                    SELECT * FROM revise_items
                    WHERE due_date <= ? AND video_id = ?
                    ORDER BY due_date ASC, id ASC
                    """,
                    (cutoff, video_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM revise_items
                    WHERE due_date <= ?
                    ORDER BY due_date ASC, id ASC
                    """,
                    (cutoff,),
                ).fetchall()
            return [dict(row) for row in rows]

        return self._run(op)

    def list_all_revise_items(self, video_id: Optional[str] = None) -> List[Dict[str, object]]:
        def op(conn: sqlite3.Connection) -> List[Dict[str, object]]:
            if video_id:
                rows = conn.execute(
                    "SELECT * FROM revise_items WHERE video_id = ? ORDER BY due_date ASC, id ASC",
                    (video_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM revise_items ORDER BY due_date ASC, id ASC"
                ).fetchall()
            return [dict(row) for row in rows]

        return self._run(op)
