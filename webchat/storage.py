"""SQLite storage for the exact model transcript and the chat's display history."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid


class ChatNotFound(LookupError):
    pass


class TranscriptConflict(RuntimeError):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class ChatStorage:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    message TEXT NOT NULL,
                    PRIMARY KEY (chat_id, position)
                );
                CREATE TABLE IF NOT EXISTS turn_meta (
                    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    turn_index INTEGER NOT NULL,
                    user_content TEXT NOT NULL,
                    assistant_content TEXT NOT NULL,
                    reasoning TEXT NOT NULL,
                    search_results TEXT NOT NULL,
                    compressed_briefs TEXT NOT NULL,
                    telemetry TEXT NOT NULL,
                    settings TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (chat_id, turn_index)
                );
            """)

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db

    def list_chats(self):
        with self._connection() as db:
            return [dict(row) for row in db.execute("SELECT * FROM chats ORDER BY updated_at DESC, id")]

    def create_chat(self, title="New chat"):
        now = _now()
        chat = {"id": uuid.uuid4().hex, "title": title, "created_at": now, "updated_at": now}
        with self._connection() as db:
            db.execute("INSERT INTO chats VALUES (:id, :title, :created_at, :updated_at)", chat)
        return chat

    def get_chat(self, chat_id):
        with self._connection() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if row is None:
                raise ChatNotFound(chat_id)
            chat = dict(row)
            chat["messages"] = self._messages(db, chat_id)
            chat["turns"] = []
            for item in db.execute("SELECT * FROM turn_meta WHERE chat_id = ? ORDER BY turn_index", (chat_id,)):
                turn = dict(item)
                del turn["chat_id"]
                for key in ("search_results", "compressed_briefs", "telemetry", "settings"):
                    turn[key] = json.loads(turn[key])
                chat["turns"].append(turn)
            return chat

    @staticmethod
    def _messages(db, chat_id):
        return [
            json.loads(row["message"])
            for row in db.execute("SELECT message FROM messages WHERE chat_id = ? ORDER BY position", (chat_id,))
        ]

    def get_messages(self, chat_id):
        with self._connection() as db:
            db.execute("BEGIN")
            if db.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone() is None:
                raise ChatNotFound(chat_id)
            return self._messages(db, chat_id)

    def delete_chat(self, chat_id):
        with self._connection() as db:
            if db.execute("DELETE FROM chats WHERE id = ?", (chat_id,)).rowcount == 0:
                raise ChatNotFound(chat_id)

    def save_turn(self, chat_id, previous, messages, turn):
        """Atomically append the new messages and their user-facing metadata."""
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT title FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if row is None:
                raise ChatNotFound(chat_id)
            saved = self._messages(db, chat_id)
            count = len(saved)
            if _json(saved) != _json(previous) or _json(messages[:count]) != _json(saved):
                raise TranscriptConflict("The chat changed during generation.")
            db.executemany(
                "INSERT INTO messages VALUES (?, ?, ?)",
                ((chat_id, index, _json(message)) for index, message in enumerate(messages[count:], count)),
            )
            now = _now()
            turn_index = db.execute(
                "SELECT COUNT(*) FROM turn_meta WHERE chat_id = ?", (chat_id,),
            ).fetchone()[0]
            db.execute(
                "INSERT INTO turn_meta VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (chat_id, turn_index, turn["user_content"], turn["assistant_content"], turn["reasoning"],
                 _json(turn["search_results"]), _json(turn["compressed_briefs"]), _json(turn["telemetry"]),
                 _json(turn["settings"]), now),
            )
            title = row["title"]
            if turn_index == 0 and title == "New chat":
                title = " ".join(turn["user_content"].split())[:72] or title
            db.execute("UPDATE chats SET title = ?, updated_at = ? WHERE id = ?", (title, now, chat_id))
