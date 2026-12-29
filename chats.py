"""
Saved chats: every question with its answer, sources and time.

Each function takes the user id from the login session and only touches that
user's chats. A chat of another user is reported as "not found".
"""

import sqlite3
import time
import uuid

import accounts
from accounts import AccountError, db

CHATS_PER_PAGE = 30
MESSAGES_PER_PAGE = 20
MAX_TITLE = 80
INTERRUPTED = "The answer was interrupted."


def clean(text):
    """Replace broken characters (half an emoji), which SQLite cannot store."""
    return text.encode("utf-8", "replace").decode()


def make_title(question):
    """Use the start of the first question, cut at a word."""
    title = " ".join(question.split())
    if len(title) <= 60:
        return title
    return (title[:60].rsplit(" ", 1)[0] if " " in title[:60] else title[:60]) + "…"


def _own_chat(con, user_id, chat_id):
    chat = con.execute(
        "SELECT id, title, updated_at FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id)).fetchone()
    if not chat:
        raise AccountError("Chat not found.", 404)
    return dict(chat)


def check(user_id, chat_id):
    """Raise AccountError if this is not one of the user's chats."""
    with db() as con:
        _own_chat(con, user_id, chat_id)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def add_question(user_id, chat_id, question):
    """Save a question whose answer is still being written. Without a chat id, a
    new chat is created. Return (chat, message id)."""
    now = time.time()
    with db(write=True) as con:
        if chat_id is None:
            chat_id = uuid.uuid4().hex
            try:
                con.execute(
                    "INSERT INTO chats (id, user_id, title, updated_at) VALUES (?, ?, ?, ?)",
                    (chat_id, user_id, make_title(question), now))
            except sqlite3.IntegrityError:  # the user was deleted
                raise AccountError("Log in again.", 401) from None
        else:
            _own_chat(con, user_id, chat_id)
            con.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
        message_id = con.execute(
            "INSERT INTO messages (chat_id, question, answer, status, created_at) VALUES (?, ?, '', 'writing', ?)",
            (chat_id, question, now)).lastrowid
        return _own_chat(con, user_id, chat_id), message_id


def save_text(message_id, text):
    """Save an unfinished answer, in case the app stops."""
    with db(write=True) as con:
        con.execute("UPDATE messages SET answer = ? WHERE id = ? AND status = 'writing'", (clean(text), message_id))


def finish(message_id, answer, sources=(), error=None, files=()):
    """Save the final answer, or what there is of it with an error message.
    "files" are the hashes of the user's current PDFs. Snippets of others are not
    saved. Does nothing if the chat was deleted in the meantime."""
    with db(write=True) as con:
        saved = con.execute(
            "UPDATE messages SET answer = ?, error = ?, status = ? WHERE id = ?",
            (clean(answer), error, "failed" if error else "done", message_id)).rowcount
        if saved:
            con.executemany(
                "INSERT INTO sources (message_id, file_hash, filename, page, snippet) VALUES (?, ?, ?, ?, ?)",
                [(message_id, s["file"], s["filename"], s["page"], s["snippet"] if s["file"] in files else None)
                 for s in sources])


def interrupt_unfinished():
    """Mark answers that were being written when the app stopped. Only at startup."""
    with db(write=True) as con:
        con.execute("UPDATE messages SET status = 'failed', error = ? WHERE status = 'writing'", (INTERRUPTED,))


def forget_removed_files(user_id, files):
    """Delete the saved snippets of all PDFs that are not in "files" any more."""
    marks = ",".join("?" * len(files))
    with db(write=True) as con:
        deleted = con.execute(
            "UPDATE sources SET snippet = NULL WHERE snippet IS NOT NULL"
            " AND message_id IN (SELECT messages.id FROM messages JOIN chats ON chats.id = chat_id WHERE user_id = ?)"
            f" AND file_hash NOT IN ({marks})", (user_id, *files)).rowcount
    if deleted:
        accounts.flush_deleted()


# ---------------------------------------------------------------------------
# Reading and managing
# ---------------------------------------------------------------------------
def list_chats(user_id, before=None):
    """Return one page of chats, last used first, and the cursor of the next page."""
    where, args = "", []
    if before:
        try:
            updated_at, chat_id = before.split("_")
            where, args = "AND (updated_at, id) < (?, ?)", [float(updated_at), chat_id]
        except ValueError:
            raise AccountError("Invalid page.") from None
    with db() as con:
        rows = [dict(r) for r in con.execute(
            f"SELECT id, title, updated_at FROM chats WHERE user_id = ? {where}"
            " ORDER BY updated_at DESC, id DESC LIMIT ?", (user_id, *args, CHATS_PER_PAGE + 1))]
    page = rows[:CHATS_PER_PAGE]
    more = len(rows) > CHATS_PER_PAGE
    return page, f"{page[-1]['updated_at']!r}_{page[-1]['id']}" if more else None


def open_chat(user_id, chat_id, files, before=None):
    """Return (chat, messages, more): the newest messages, or those before a
    message id, oldest first. "files" are the hashes of the user's current PDFs."""
    with db() as con:
        chat = _own_chat(con, user_id, chat_id)
        rows = con.execute(
            "SELECT * FROM messages WHERE chat_id = ? AND id < ? ORDER BY id DESC LIMIT ?",
            (chat_id, min(max(before or 2 ** 62, 0), 2 ** 62), MESSAGES_PER_PAGE + 1)).fetchall()
        messages = [
            {
                "id": m["id"], "question": m["question"], "answer": m["answer"], "error": m["error"],
                "writing": m["status"] == "writing", "time": m["created_at"],
                "sources": [
                    {"filename": s["filename"], "page": s["page"], "file": s["file_hash"],
                     "snippet": s["snippet"], "removed": s["file_hash"] not in files}
                    for s in con.execute("SELECT * FROM sources WHERE message_id = ? ORDER BY id", (m["id"],))
                ],
            }
            for m in reversed(rows[:MESSAGES_PER_PAGE])
        ]
    return chat, messages, len(rows) > MESSAGES_PER_PAGE


def rename(user_id, chat_id, title):
    title = " ".join(clean(title).split()) if isinstance(title, str) else ""
    if not 1 <= len(title) <= MAX_TITLE:
        raise AccountError(f"The title must have 1 to {MAX_TITLE} characters.")
    with db(write=True) as con:
        _own_chat(con, user_id, chat_id)
        con.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))
        return _own_chat(con, user_id, chat_id)


def delete(user_id, chat_id):
    with db(write=True) as con:
        _own_chat(con, user_id, chat_id)
        con.execute("DELETE FROM chats WHERE id = ?", (chat_id,))  # messages and sources cascade
    accounts.flush_deleted()


def delete_all(user_id):
    with db(write=True) as con:
        con.execute("DELETE FROM chats WHERE user_id = ?", (user_id,))
    accounts.flush_deleted()
