"""
Saved chats: every question with its answer, sources and time.

Each function takes the user id from the login session and only touches that
user's chats. A chat of another user is reported as "not found".
"""

import time
import uuid

import psycopg

from accounts import AccountError
from db import INSTANCE, db

CHATS_PER_PAGE = 30
MESSAGES_PER_PAGE = 20
MAX_TITLE = 80
INTERRUPTED = "The answer was interrupted."


def clean(text):
    """Replace characters that Postgres cannot store: half an emoji and NUL."""
    return text.replace("\0", "").encode("utf-8", "replace").decode()


def make_title(question):
    """Use the start of the first question, cut at a word."""
    title = " ".join(question.split())
    if len(title) <= 60:
        return title
    return (title[:60].rsplit(" ", 1)[0] if " " in title[:60] else title[:60]) + "…"


def _own_chat(con, user_id, chat_id):
    chat = con.execute(
        "SELECT id, title, updated_at FROM chats WHERE id = %s AND user_id = %s",
        (clean(chat_id), user_id)).fetchone()
    if not chat:
        raise AccountError("Chat not found.", 404)
    return chat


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
                    "INSERT INTO chats (id, user_id, title, updated_at) VALUES (%s, %s, %s, %s)",
                    (chat_id, user_id, make_title(question), now))
            except psycopg.errors.ForeignKeyViolation:  # the user was deleted
                raise AccountError("Log in again.", 401) from None
        else:
            _own_chat(con, user_id, chat_id)
            con.execute("UPDATE chats SET updated_at = %s WHERE id = %s", (now, chat_id))
        message_id = con.execute(
            "INSERT INTO messages (chat_id, question, answer, status, worker, created_at)"
            " VALUES (%s, %s, '', 'writing', %s, %s) RETURNING id",
            (chat_id, question, INSTANCE, now)).fetchone()["id"]
        return _own_chat(con, user_id, chat_id), message_id


def save_text(message_id, text):
    """Save an unfinished answer, in case the app stops."""
    with db(write=True) as con:
        con.execute("UPDATE messages SET answer = %s WHERE id = %s AND status = 'writing'", (clean(text), message_id))


def finish(user_id, message_id, answer, sources=(), error=None):
    """Save the final answer, or what there is of it with an error message. Snippets
    of PDFs that were removed in the meantime are not saved. Does nothing if the chat
    was deleted."""
    # With the lock, no PDF can be removed between the check and the saving.
    with db(write=True, lock=f"files:{user_id}") as con:
        saved = con.execute(
            "UPDATE messages SET answer = %s, error = %s, status = %s, worker = NULL WHERE id = %s"
            " AND chat_id IN (SELECT id FROM chats WHERE user_id = %s)",
            (clean(answer), error, "failed" if error else "done", message_id, user_id)).rowcount
        for s in sources if saved else ():
            con.execute(
                "INSERT INTO sources (message_id, file_hash, filename, page, snippet) VALUES (%s, %s, %s, %s,"
                " (SELECT %s::text FROM files WHERE user_id = %s AND file_hash = %s AND active))",
                (message_id, s["file"], s["filename"], s["page"], s["snippet"], user_id, s["file"]))


def forget_removed_files(con, user_id):
    """Delete the saved snippets of all PDFs that the user does not have any more."""
    con.execute(
        "UPDATE sources SET snippet = NULL WHERE snippet IS NOT NULL"
        " AND message_id IN (SELECT messages.id FROM messages JOIN chats ON chats.id = chat_id WHERE user_id = %s)"
        " AND file_hash NOT IN (SELECT file_hash FROM files WHERE user_id = %s AND active)", (user_id, user_id))


# ---------------------------------------------------------------------------
# Reading and managing
# ---------------------------------------------------------------------------
def list_chats(user_id, before=None):
    """Return one page of chats, last used first, and the cursor of the next page."""
    where, args = "", []
    if before:
        try:
            updated_at, chat_id = clean(before).split("_")
            where, args = "AND (updated_at, id) < (%s, %s)", [float(updated_at), chat_id]
        except ValueError:
            raise AccountError("Invalid page.") from None
    with db() as con:
        rows = con.execute(
            f"SELECT id, title, updated_at FROM chats WHERE user_id = %s {where}"
            " ORDER BY updated_at DESC, id DESC LIMIT %s", (user_id, *args, CHATS_PER_PAGE + 1)).fetchall()
    page = rows[:CHATS_PER_PAGE]
    more = len(rows) > CHATS_PER_PAGE
    return page, f"{page[-1]['updated_at']!r}_{page[-1]['id']}" if more else None


def open_chat(user_id, chat_id, before=None):
    """Return (chat, messages, more): the newest messages, or those before a
    message id, oldest first."""
    with db() as con:
        chat = _own_chat(con, user_id, chat_id)
        rows = con.execute(
            "SELECT * FROM messages WHERE chat_id = %s AND id < %s ORDER BY id DESC LIMIT %s",
            (chat_id, min(max(before or 2 ** 62, 0), 2 ** 62), MESSAGES_PER_PAGE + 1)).fetchall()
        rows, more = rows[:MESSAGES_PER_PAGE], len(rows) > MESSAGES_PER_PAGE
        sources = {}
        for s in con.execute(
                "SELECT sources.*, EXISTS (SELECT 1 FROM files WHERE user_id = %s AND active"
                " AND files.file_hash = sources.file_hash) AS here"
                " FROM sources WHERE message_id = ANY(%s) ORDER BY id", (user_id, [m["id"] for m in rows])):
            sources.setdefault(s["message_id"], []).append({
                "filename": s["filename"], "page": s["page"], "file": s["file_hash"],
                "snippet": s["snippet"], "removed": not s["here"]})
        messages = [
            {
                "id": m["id"], "question": m["question"], "answer": m["answer"], "error": m["error"],
                "writing": m["status"] == "writing", "time": m["created_at"],
                "sources": sources.get(m["id"], []),
            }
            for m in reversed(rows)
        ]
    return chat, messages, more


def rename(user_id, chat_id, title):
    title = " ".join(clean(title).split()) if isinstance(title, str) else ""
    if not 1 <= len(title) <= MAX_TITLE:
        raise AccountError(f"The title must have 1 to {MAX_TITLE} characters.")
    with db(write=True) as con:
        _own_chat(con, user_id, chat_id)
        con.execute("UPDATE chats SET title = %s WHERE id = %s", (title, chat_id))
        return _own_chat(con, user_id, chat_id)


def delete(user_id, chat_id):
    with db(write=True) as con:
        _own_chat(con, user_id, chat_id)
        con.execute("DELETE FROM chats WHERE id = %s", (chat_id,))  # messages and sources cascade


def delete_all(user_id):
    with db(write=True) as con:
        con.execute("DELETE FROM chats WHERE user_id = %s", (user_id,))
