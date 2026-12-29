"""
The original PDFs, for opening a source at its page.

Files are saved as PDF_DIR/<user folder>/<random name>.pdf. The table "pdfs" says
which user owns which file. A file is listed in "pdf_cleanup" before it is written
and again before it is deleted, so a crash never leaves an unknown file behind.
"""

import os
import sqlite3
import uuid

from accounts import BASE_DIR, AccountError, db, env, env_int

PDF_DIR = env("PDF_DIR", os.path.join(BASE_DIR, "pdf_files"))
MAX_STORAGE_MB = env_int("MAX_STORAGE_MB_PER_USER", 300)
MAX_STORAGE = MAX_STORAGE_MB * 1024 * 1024


def full_path(stored):
    return os.path.join(PDF_DIR, *stored.split("/"))


def write(folder, data):
    """Save the bytes under a random name. Call attach or discard afterwards."""
    stored = f"{folder}/{uuid.uuid4().hex}.pdf"
    with db(write=True) as con:
        con.execute("INSERT INTO pdf_cleanup VALUES (?)", (stored,))
    try:
        os.makedirs(os.path.dirname(full_path(stored)), exist_ok=True)
        with open(full_path(stored), "wb") as f:
            f.write(data)
    except OSError:
        discard([stored])
        raise
    return stored


def attach(user_id, file_hash, stored, size):
    """Make a written file the user's PDF. Fails if the user was deleted."""
    try:
        with db(write=True) as con:
            con.execute(
                "INSERT OR REPLACE INTO pdfs (user_id, file_hash, stored, size) VALUES (?, ?, ?, ?)",
                (user_id, file_hash, stored, size))
            con.execute("DELETE FROM pdf_cleanup WHERE stored = ?", (stored,))
    except sqlite3.IntegrityError:
        raise AccountError("Log in again.", 401) from None


def discard(names):
    """Delete files that are listed in pdf_cleanup. A file that is being read
    cannot be deleted on Windows; it stays listed for the next start."""
    for stored in names:
        try:
            os.remove(full_path(stored))
        except FileNotFoundError:
            pass
        except OSError:
            continue
        with db(write=True) as con:
            con.execute("DELETE FROM pdf_cleanup WHERE stored = ?", (stored,))


def remove(user_id, hashes=None):
    """Delete the user's PDFs, or only those with the given hashes."""
    with db(write=True) as con:
        rows = con.execute("SELECT file_hash, stored FROM pdfs WHERE user_id = ?", (user_id,)).fetchall()
        rows = [r for r in rows if hashes is None or r["file_hash"] in hashes]
        con.executemany("INSERT OR IGNORE INTO pdf_cleanup VALUES (?)", [(r["stored"],) for r in rows])
        con.executemany(
            "DELETE FROM pdfs WHERE user_id = ? AND file_hash = ?", [(user_id, r["file_hash"]) for r in rows])
    discard([r["stored"] for r in rows])


def find(user_id, file_hash):
    """Return the path of the user's own PDF, or None."""
    with db() as con:
        row = con.execute(
            "SELECT stored FROM pdfs WHERE user_id = ? AND file_hash = ?", (user_id, file_hash)).fetchone()
    path = full_path(row["stored"]) if row else None
    return path if path and os.path.isfile(path) else None


def sizes(user_id):
    """Return {file_hash: bytes} of the user's saved PDFs."""
    with db() as con:
        return {r["file_hash"]: r["size"] for r in
                con.execute("SELECT file_hash, size FROM pdfs WHERE user_id = ?", (user_id,))}


def clean_up():
    """Finish deletions and remove unfinished files of the last run. Only at startup."""
    with db() as con:
        names = [r["stored"] for r in con.execute("SELECT stored FROM pdf_cleanup")]
    discard(names)
    for folder in {os.path.dirname(full_path(n)) for n in names}:
        try:
            os.rmdir(folder)  # works only if it is empty
        except OSError:
            pass
