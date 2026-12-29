"""
Documents of the users: upload, queue, indexing and search.

Every function takes the user id from the login session, and every query is limited
to it. The queue is in the database. After a restart, indexing goes on after the last
saved page. A file is used for answers only when all of it is saved ("active").
"""

import contextlib
import hashlib
import io
import logging
import os
import re
import threading
import time
import uuid

import psycopg
from langchain_text_splitters import RecursiveCharacterTextSplitter
from psycopg_pool import PoolTimeout
from pypdf import PdfReader

import chats
import db as database
import storage
from accounts import AccountError
from db import ALIVE, INSTANCE, db, env_int
from embedder import embed
from keywords import SEARCH, fuse, question_terms, text_vector, words_of

log = logging.getLogger("app")

MAX_UPLOAD_MB = env_int("MAX_UPLOAD_MB", 10)
MAX_PDFS_PER_USER = env_int("MAX_PDFS_PER_USER", 10)
MAX_STORAGE_MB = env_int("MAX_STORAGE_MB_PER_USER", 50)
MAX_APP_STORAGE_MB = env_int("MAX_APP_STORAGE_MB", 900)  # Supabase free: 1 GB
MAX_DATABASE_MB = env_int("MAX_DATABASE_MB", 400)  # Supabase free: 500 MB, then read-only
MAX_PAGES = env_int("MAX_PAGES_PER_PDF", 200)
MAX_CHUNKS = 4000  # per PDF; 200 pages full of text have about 1100
MAX_ATTEMPTS = 3  # starts of a file without any progress
MAX_PAGE_SECONDS = 600
MB = 1024 * 1024

TOP_K = 6  # how many chunks to retrieve per question
CANDIDATES = 20  # chunks taken from each of the two searches before they are combined

PDF_LIMIT_MESSAGE = f"PDF limit reached. You can keep up to {MAX_PDFS_PER_USER} PDFs."
STORAGE_LIMIT_MESSAGE = f"Storage limit reached. You can keep up to {MAX_STORAGE_MB} MB of PDFs."
APP_FULL_MESSAGE = "DocMind's storage is full. Ask the admin."
INTERRUPTED = "The upload was interrupted. Upload the file again."

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,  # characters; stays within the embedding model's 256-token limit
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""],
)

UNFINISHED = "state IN ('uploading', 'queued', 'indexing')"


class PDFError(Exception):
    """A problem with one uploaded file, safe to show in the UI."""


class Stopped(Exception):
    """The file was removed, or another copy of the app works on it now."""


def user_lock(user_id):
    return f"files:{user_id}"


# ---------------------------------------------------------------------------
# Questions go first: indexing pauses while one is being answered
# ---------------------------------------------------------------------------
class Priority:
    def __init__(self):
        self.changed = threading.Condition()
        self.questions = 0
        self.run_until = 0

    def begin(self):
        with self.changed:
            self.questions += 1

    def end(self):
        with self.changed:
            self.questions -= 1
            self.changed.notify_all()

    def wait(self):
        """Called by the indexer between small steps."""
        if not self.questions or time.monotonic() < self.run_until:
            return
        with self.changed:
            if not self.changed.wait_for(lambda: not self.questions, timeout=60):
                # Questions without a break must not stop indexing for ever.
                self.run_until = time.monotonic() + 10


priority = Priority()


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def active_files(user_id):
    """Return {file_hash: filename} of the documents that are ready."""
    with db() as con:
        return {r["file_hash"]: r["filename"] for r in con.execute(
            "SELECT file_hash, filename FROM files WHERE user_id = %s AND active", (user_id,))}


def find_pdf(user_id, file_hash):
    """Return the place of one of the user's PDFs in the bucket, or None."""
    if not re.fullmatch(r"[0-9a-f]{64}", file_hash):
        return None
    with db() as con:
        row = con.execute(
            "SELECT stored FROM files WHERE user_id = %s AND file_hash = %s AND active",
            (user_id, file_hash)).fetchone()
    return row and row["stored"]


def _positions(con):
    """Return {file id: place in the queue}; 1 is next. Users take turns: first the
    first file of every user, then the second ones."""
    return {r["id"]: r["place"] for r in con.execute(
        "SELECT id, ROW_NUMBER() OVER (ORDER BY round, last_served, seq) AS place FROM ("
        " SELECT files.id, seq, last_served, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY seq) AS round"
        " FROM files JOIN users ON users.id = user_id WHERE state = 'queued') AS waiting")}


def _job(row, positions):
    """What the page shows about an upload."""
    job = {k: row[k] for k in (
        "id", "filename", "size", "state", "error", "status", "page", "total_pages",
        "pages_without_text", "chunks_added", "indexed_as")}
    if job["state"] == "uploading":
        job["state"] = "queued"
    if job["state"] == "indexing":
        job["page"] = min(row["page"] + 1, row["total_pages"])  # the page being worked on
    return {**job, "position": positions.get(row["id"])}


def overview(user_id):
    """Return (documents {hash: filename}, uploads shown to the user)."""
    with db() as con:
        rows = con.execute(
            "SELECT * FROM files WHERE user_id = %s AND (active OR listed) ORDER BY seq", (user_id,)).fetchall()
        positions = _positions(con) if any(r["state"] == "queued" for r in rows) else {}
    old = time.time() - 86400
    return (
        {r["file_hash"]: r["filename"] for r in rows if r["active"]},
        [_job(r, positions) for r in rows if r["listed"] and (r["finished_at"] or time.time()) > old],
    )


def has_unfinished(user_id):
    with db() as con:
        return bool(con.execute(
            f"SELECT 1 FROM files WHERE user_id = %s AND {UNFINISHED} LIMIT 1", (user_id,)).fetchone())


def search(user_id, question):
    """Return the TOP_K chunks of the user's documents for a question."""
    vector, terms = embed(question), question_terms(question)
    with db() as con:
        meaning = con.execute(
            "SELECT c.id AS chunk_id, c.text, c.page, f.file_hash, f.filename AS source"
            " FROM chunks c JOIN files f ON f.id = c.file_id AND f.user_id = c.user_id"
            " WHERE c.user_id = %s AND f.active ORDER BY c.embedding <=> %s::halfvec, c.id LIMIT %s",
            (user_id, vector, CANDIDATES)).fetchall()
        exact = con.execute(
            SEARCH, {"user_id": user_id, "terms": terms, "limit": CANDIDATES}).fetchall() if terms and meaning else []
    return fuse([meaning, exact], TOP_K)


# ---------------------------------------------------------------------------
# Upload and Clear
# ---------------------------------------------------------------------------
def clean_filename(name):
    name = chats.clean(name).replace("\\", "/").rsplit("/", 1)[-1].strip()
    return name[-200:] or "document.pdf"


def add_uploads(user_id, uploads):
    """Save the uploaded files (name, data) in the bucket and queue them. Return the
    ids. A file that goes over a limit gets an error, the others are still accepted."""
    now, added, to_save = time.time(), [], []
    # The lock is for all users, because the total size is checked too. It is short:
    # the slow part, sending the files to the bucket, comes later.
    with db(write=True, lock="uploads") as con:
        con.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"{database.DB_SCHEMA}:{user_lock(user_id)}",))
        # The upload may have taken long enough for the user to be blocked or deleted.
        if not con.execute("SELECT 1 FROM users WHERE id = %s AND status = 'approved'", (user_id,)).fetchone():
            raise AccountError("Log in again.", 401)

        # Forget finished uploads, so the page only shows this upload and unfinished
        # files. What finished just now is kept until the page has seen the result.
        con.execute("DELETE FROM files WHERE user_id = %s AND NOT active AND finished_at < %s", (user_id, now - 5))
        con.execute("UPDATE files SET listed = FALSE WHERE user_id = %s AND finished_at < %s", (user_id, now - 5))

        rows = con.execute(
            f"SELECT * FROM files WHERE user_id = %s AND (active OR {UNFINISHED}) ORDER BY active DESC, seq",
            (user_id,)).fetchall()
        ready = {r["file_hash"]: r["filename"] for r in rows if r["active"]}
        # Bytes per file name when everything that is waiting has been saved. A new
        # version of a file replaces the old one, so names are counted once.
        sizes = {r["filename"]: r["size"] for r in rows}
        total = con.execute(
            "SELECT COALESCE(SUM(size), 0)::bigint AS pdfs, pg_database_size(current_database()) AS database"
            " FROM files WHERE stored IS NOT NULL").fetchone()
        app_bytes, database_full = total["pdfs"], total["database"] > MAX_DATABASE_MB * MB

        for name, data in uploads:
            name, size, file_id = clean_filename(name), len(data), uuid.uuid4().hex
            file_hash = hashlib.sha256(data).hexdigest()
            status = error = stored = None
            if file_hash in ready:
                status = "duplicate"  # unchanged files stop here
            elif not data:
                error = "The file is empty."
            elif b"%PDF-" not in data[:1024]:
                error = "This is not a PDF file."
            elif name not in sizes and len(sizes) >= MAX_PDFS_PER_USER:
                error = PDF_LIMIT_MESSAGE
            elif sum(s for n, s in sizes.items() if n != name) + size > MAX_STORAGE_MB * MB:
                error = STORAGE_LIMIT_MESSAGE
            elif database_full or app_bytes + size > MAX_APP_STORAGE_MB * MB:
                error = APP_FULL_MESSAGE
            else:
                stored = f"{uuid.uuid4().hex}.pdf"
                sizes[name] = size
                app_bytes += size
                to_save.append((file_id, stored, data))
            state = "error" if error else "ready" if status else "uploading"
            con.execute(
                "INSERT INTO files (id, user_id, file_hash, filename, size, stored, state, status, indexed_as,"
                " error, worker, finished_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (file_id, user_id, file_hash, name, size, stored, state, status, ready.get(file_hash), error,
                 INSTANCE, None if stored else now))
            added.append(file_id)

    # An upload is confirmed only when its file is safe in the bucket.
    for file_id, stored, data in to_save:
        try:
            storage.save(stored, data)
        except storage.StorageError as e:
            log.warning("A PDF could not be saved (%s).", e)
            _fail(file_id, "The file could not be saved. Upload it again.")
            continue
        with db(write=True) as con:
            if not con.execute(
                    "UPDATE files SET state = 'queued', worker = NULL WHERE id = %s AND state = 'uploading'"
                    " AND worker = %s", (file_id, INSTANCE)).rowcount:
                # Cleared in the meantime: the PDF is already on the list, delete it now.
                con.execute("UPDATE pdf_cleanup SET not_before = 0 WHERE stored = %s", (stored,))
                maintenance_due.set()
    work_due.set()

    with db() as con:
        rows = {r["id"]: r for r in con.execute(
            "SELECT * FROM files WHERE id = ANY(%s) AND user_id = %s", (added, user_id))}
        positions = _positions(con)
    return [_job(rows[i], positions) for i in added if i in rows]


def clear(user_id):
    """Delete all documents and unfinished uploads of one user."""
    with db(write=True, lock=user_lock(user_id)) as con:
        con.execute("DELETE FROM files WHERE user_id = %s", (user_id,))
        chats.forget_removed_files(con, user_id)
    storage.sweep()


# ---------------------------------------------------------------------------
# Indexing: one thread, one file at a time
# ---------------------------------------------------------------------------
work_due = threading.Event()
maintenance_due = threading.Event()


def _fail(file_id, message):
    """End a file with an error. Nothing of it is kept except this message."""
    with db(write=True) as con:
        con.execute(
            "UPDATE files SET state = 'error', error = %s, stored = NULL, worker = NULL, finished_at = %s"
            f" WHERE id = %s AND worker = %s AND {UNFINISHED}", (message, time.time(), file_id, INSTANCE))
        con.execute(
            "DELETE FROM chunks WHERE file_id = (SELECT id FROM files WHERE id = %s AND state = 'error')", (file_id,))
    maintenance_due.set()


def recover():
    """Take care of what stopped copies of the app left behind."""
    with db(write=True, lock="queue") as con:
        con.execute("DELETE FROM instances WHERE seen_at < now() - interval '1 day'")
        dead = f"worker IS NOT NULL AND worker != %s AND worker NOT IN ({ALIVE})"
        con.execute(
            "UPDATE files SET state = 'error', error = %s, stored = NULL, worker = NULL, finished_at = %s"
            f" WHERE state = 'uploading' AND {dead}", (INTERRUPTED, time.time(), INSTANCE))
        con.execute(f"UPDATE files SET state = 'queued', worker = NULL WHERE state = 'indexing' AND {dead}", (INSTANCE,))
        con.execute(
            "UPDATE messages SET status = 'failed', error = %s, worker = NULL"
            f" WHERE status = 'writing' AND {dead}", (chats.INTERRUPTED, INSTANCE))


def _next_file():
    """Take the next file of the user whose turn it is, or return None."""
    now = time.time()
    with db(write=True, lock="queue") as con:
        # This copy indexes one file at a time, so another one of its own was given up.
        con.execute("UPDATE files SET state = 'queued', worker = NULL WHERE state = 'indexing' AND worker = %s", (INSTANCE,))
        row = con.execute(
            "SELECT files.id, user_id FROM files JOIN users ON users.id = user_id"
            " WHERE state = 'queued' AND not_before <= %s ORDER BY last_served, seq LIMIT 1 FOR UPDATE OF files", (now,)
        ).fetchone()
        if not row:
            return None
        con.execute("UPDATE users SET last_served = %s WHERE id = %s", (now, row["user_id"]))
        return con.execute(
            "UPDATE files SET state = 'indexing', worker = %s, attempts = attempts + 1 WHERE id = %s RETURNING *",
            (INSTANCE, row["id"])).fetchone()


def _update(con, file, sql, args=()):
    """Change the file, but only while this copy of the app still works on it."""
    if not con.execute(
            f"UPDATE files SET {sql} WHERE id = %s AND worker = %s AND state = 'indexing'",
            (*args, file["id"], INSTANCE)).rowcount:
        raise Stopped


def _open(data):
    try:
        reader = PdfReader(io.BytesIO(data))
        # Some PDFs are encrypted with an empty password and open normally.
        locked = reader.is_encrypted and not reader.decrypt("")
        total = 0 if locked else len(reader.pages)
    except Exception as e:
        log.warning("PDF read failed: %s", type(e).__name__)
        raise PDFError("The PDF is corrupt or cannot be read.") from None
    if locked:
        raise PDFError("The PDF is password-protected. Remove the password and upload it again.")
    if not total:
        raise PDFError("The PDF has no pages.")
    if total > MAX_PAGES:
        raise PDFError(f"This PDF has {total} pages. The limit is {MAX_PAGES} pages.")
    return reader, total


def _read_page(reader, number):
    end = time.monotonic() + MAX_PAGE_SECONDS

    def step(*_):
        priority.wait()
        if time.monotonic() > end:
            raise PDFError(f"Page {number} is too complex to read.")

    try:
        text = reader.pages[number - 1].extract_text(visitor_operand_before=step) or ""
    except PDFError:
        raise
    except Exception as e:
        log.warning("PDF read failed: %s", type(e).__name__)
        raise PDFError("The PDF is corrupt or cannot be read.") from None
    # Drop characters that cannot be stored as UTF-8 text.
    return text.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")


def _index(file):
    """Index one file page by page. Every page is saved together with the progress."""
    data = None
    if file["file_hash"] not in active_files(file["user_id"]):
        data = storage.load(file["stored"])
        if data is None or hashlib.sha256(data).hexdigest() != file["file_hash"]:
            raise PDFError(INTERRUPTED)
        reader, total = _open(data)
        with db(write=True) as con:
            _update(con, file, "total_pages = %s", (total,))

        saved = file["chunks_added"]
        for number in range(file["page"] + 1, total + 1):
            text = _read_page(reader, number)
            rows = []
            for chunk in splitter.split_text(text) if text.strip() else []:
                priority.wait()
                words = words_of(chunk)
                rows.append((chunk, len(words), text_vector(words), embed(chunk)))
            saved += len(rows)
            if saved > MAX_CHUNKS:
                raise PDFError("This PDF has too much text. Split it into smaller PDFs.")
            with db(write=True) as con:
                _update(con, file, "page = %s, chunks_added = %s, pages_without_text = pages_without_text + %s,"
                                   " attempts = 0", (number, saved, 0 if rows else 1))
                if rows:
                    con.execute(
                        "INSERT INTO chunks (user_id, file_id, page, text, words, keywords, embedding)"
                        " SELECT %s, %s, %s, t, w, k::tsvector, e::halfvec"
                        " FROM unnest(%s::text[], %s::int[], %s::text[], %s::text[]) AS new(t, w, k, e)",
                        (file["user_id"], file["id"], number, *map(list, zip(*rows))))
        if not saved:
            raise PDFError("No text found. This looks like a scanned PDF, and OCR is not supported.")

    # Swap the older version of a file with the same name for this one, all at once.
    with db(write=True, lock=user_lock(file["user_id"])) as con:
        same = con.execute(
            "SELECT filename FROM files WHERE user_id = %s AND file_hash = %s AND active",
            (file["user_id"], file["file_hash"])).fetchone()
        if same:
            _update(con, file, "state = 'ready', status = 'duplicate', indexed_as = %s, stored = NULL, worker = NULL,"
                               " chunks_added = 0, finished_at = %s", (same["filename"], time.time()))
            con.execute("DELETE FROM chunks WHERE file_id = %s", (file["id"],))
        else:
            old = con.execute(
                "DELETE FROM files WHERE user_id = %s AND filename = %s AND active",
                (file["user_id"], file["filename"])).rowcount
            _update(con, file, "state = 'ready', active = TRUE, status = %s, worker = NULL, finished_at = %s",
                    ("replaced" if old else "added", time.time()))
            if old:
                chats.forget_removed_files(con, file["user_id"])
    maintenance_due.set()


def index_next():
    """Index one file. Return False if nothing is waiting."""
    file = _next_file()
    if not file:
        return False
    try:
        if file["attempts"] > MAX_ATTEMPTS:
            raise PDFError("This file could not be indexed. Try a smaller PDF.")
        _index(file)
    except Stopped:
        pass
    except PDFError as e:
        _fail(file["id"], str(e))
    except (storage.StorageError, psycopg.OperationalError, PoolTimeout) as e:
        # A short problem of Supabase. The saved pages are kept.
        log.warning("Indexing paused (%s); trying again soon.", type(e).__name__)
        with db(write=True) as con:
            _update(con, file, "state = 'queued', worker = NULL, not_before = %s", (time.time() + 30 * file["attempts"],))
    except Exception as e:
        log_error("Indexing failed", e)
        _fail(file["id"], "Could not index this file.")
    return True


def log_error(message, e):
    """Log where an error happened, without its text: that can contain user data."""
    places, tb = [], e.__traceback__
    while tb:
        places.append(f"{os.path.basename(tb.tb_frame.f_code.co_filename)}:{tb.tb_lineno}")
        tb = tb.tb_next
    log.error("%s: %s at %s", message, type(e).__name__, " > ".join(places[-6:]))


def _index_loop():
    # On Linux this lowers only this thread, so pages stay quick while it works.
    with contextlib.suppress(AttributeError, OSError):
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    while True:
        work_due.clear()
        try:
            while index_next():
                pass
        except Exception as e:
            log_error("The indexer has a problem", e)
        work_due.wait(15)


def _maintenance_loop():
    while True:
        maintenance_due.clear()
        try:
            database.heartbeat()
            recover()
            storage.sweep()
        except Exception as e:
            log_error("Maintenance failed", e)
        maintenance_due.wait(min(15, database.LEASE / 4))


def start():
    database.heartbeat()
    recover()
    threading.Thread(target=_maintenance_loop, name="maintenance", daemon=True).start()
    threading.Thread(target=_index_loop, name="indexer", daemon=True).start()
