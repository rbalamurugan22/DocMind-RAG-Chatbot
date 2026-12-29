"""
Accounts, login sessions and daily limits, stored in one SQLite file.

This module does not know about Flask or ChromaDB, so create_admin.py can use it
without loading the embedding model.
"""

import hashlib
import os
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(BASE_DIR, ".env")
load_dotenv(ENV_FILE)


def env(name, default=""):
    """Read a setting; blank values fall back to the default."""
    return (os.getenv(name) or "").strip() or default


def env_int(name, default):
    """Read a whole-number setting that must be at least 1."""
    value = env(name, str(default))
    if not value.isdecimal() or int(value) < 1:
        raise SystemExit(f"{name} in .env must be a whole number of 1 or more.")
    return int(value)


DB_PATH = env("DB_PATH", os.path.join(BASE_DIR, "docmind.db"))
USER_DAILY_QUESTIONS = env_int("USER_DAILY_QUESTIONS", 80)
APP_DAILY_QUESTIONS = env_int("APP_DAILY_QUESTIONS", 450)
SESSION_HOURS = env_int("SESSION_HOURS", 12)

USER_ZONE = ZoneInfo("Asia/Kolkata")
APP_ZONE = ZoneInfo("America/Los_Angeles")  # Gemini resets its free quota here

MAX_WRONG_PASSWORDS = 5
LOCK_SECONDS = 15 * 60
MIN_PASSWORD, MAX_PASSWORD = 8, 200
MAX_DAILY_LIMIT = 100_000

# The single-user version kept all documents here. The first admin inherits it.
LEGACY_COLLECTION = "knowledge_base"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,  -- ids are never reused
    name          TEXT NOT NULL,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('user', 'admin')),
    status        TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'blocked')),
    must_change   INTEGER NOT NULL DEFAULT 0,
    daily_limit   INTEGER,                            -- NULL means the default limit
    collection    TEXT NOT NULL UNIQUE,               -- this user's ChromaDB collection
    created_at    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS user_usage (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    day     TEXT NOT NULL,
    count   INTEGER NOT NULL,
    PRIMARY KEY (user_id, day)
);
CREATE TABLE IF NOT EXISTS app_usage (
    day   TEXT PRIMARY KEY,
    count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS login_failures (
    username     TEXT PRIMARY KEY,
    count        INTEGER NOT NULL,
    locked_until REAL NOT NULL,
    updated_at   REAL NOT NULL
);
-- Vector data that must still be removed from disk; retried at every start.
CREATE TABLE IF NOT EXISTS cleanup (
    kind  TEXT NOT NULL CHECK (kind IN ('collection', 'segment')),
    value TEXT NOT NULL,
    PRIMARY KEY (kind, value)
);
-- Saved original PDFs, see pdf_store.py. "stored" is the path below PDF_DIR.
CREATE TABLE IF NOT EXISTS pdfs (
    user_id   INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    file_hash TEXT NOT NULL,
    stored    TEXT NOT NULL UNIQUE,
    size      INTEGER NOT NULL,
    PRIMARY KEY (user_id, file_hash)
);
CREATE TABLE IF NOT EXISTS pdf_cleanup (
    stored TEXT PRIMARY KEY
);
-- Saved chats, see chats.py.
CREATE TABLE IF NOT EXISTS chats (
    id         TEXT PRIMARY KEY,                      -- random
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT NOT NULL,
    updated_at REAL NOT NULL                          -- time of the last question
);
CREATE INDEX IF NOT EXISTS chats_of_user ON chats (user_id, updated_at, id);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id    TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    error      TEXT,                                  -- why the answer is missing or incomplete
    status     TEXT NOT NULL CHECK (status IN ('writing', 'done', 'failed')),
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_of_chat ON messages (chat_id, id);
CREATE TABLE IF NOT EXISTS sources (
    id         INTEGER PRIMARY KEY,
    message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    file_hash  TEXT NOT NULL,
    filename   TEXT NOT NULL,
    page       INTEGER NOT NULL,
    snippet    TEXT                                   -- NULL after the PDF was removed
);
CREATE INDEX IF NOT EXISTS sources_of_message ON sources (message_id);
"""


class AccountError(Exception):
    """A problem with a message that is safe to show in the UI."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class LimitReached(AccountError):
    def __init__(self, message):
        super().__init__(message, 429)


@contextmanager
def db(write=False):
    """One transaction. Writers take the lock first, so check-then-update is safe."""
    con = sqlite3.connect(DB_PATH, timeout=15, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA secure_delete = ON")
        con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield con
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def back_up_before_upgrade(con):
    """Copy a database from before saved chats into backups/, once."""
    tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "users" not in tables or "chats" in tables:
        return
    folder = os.path.join(os.path.dirname(os.path.abspath(DB_PATH)), "backups")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"docmind-before-chats-{time.strftime('%Y%m%d-%H%M%S')}.db")
    backup = sqlite3.connect(path)
    try:
        con.backup(backup)
    finally:
        backup.close()
    print(f"The accounts database was backed up to {path}")


def init_db():
    con = sqlite3.connect(DB_PATH, timeout=15)
    try:
        back_up_before_upgrade(con)
        con.execute("PRAGMA journal_mode = WAL")
        con.executescript(SCHEMA)
    finally:
        con.close()


init_db()


def keep_open():
    """Keep one connection open while the server runs. Otherwise SQLite merges and
    deletes its log file after every request, which made each question slower."""
    global _open_connection
    _open_connection = sqlite3.connect(DB_PATH, check_same_thread=False)
    _open_connection.execute("SELECT COUNT(*) FROM users").fetchone()


def flush_deleted():
    """Remove deleted text from SQLite's log file as well. If another request is
    reading right now, SQLite does it later."""
    con = sqlite3.connect(DB_PATH, timeout=1)
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.OperationalError:
        pass
    finally:
        con.close()


def get_secret_key():
    """Return SECRET_KEY, creating a random one in .env the first time."""
    key = env("SECRET_KEY")
    if key:
        return key
    key = secrets.token_hex(32)
    lines = []
    if os.path.exists(ENV_FILE):
        with open(ENV_FILE, encoding="utf-8") as f:
            lines = [l for l in f.read().splitlines() if not re.match(r"\s*SECRET_KEY\s*=", l)]
    temp = ENV_FILE + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        f.write("\n".join([*lines, f"SECRET_KEY={key}"]) + "\n")
    os.replace(temp, ENV_FILE)
    return key


# ---------------------------------------------------------------------------
# Creating accounts and passwords
# ---------------------------------------------------------------------------
def clean_username(username):
    return username.strip().lower()


def check_new_password(password, confirm):
    if len(password) < MIN_PASSWORD:
        raise AccountError(f"Password must have at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise AccountError(f"Password is too long (max {MAX_PASSWORD} characters).")
    if password != confirm:
        raise AccountError("The two passwords do not match.")


def _create_user(name, username, password, confirm, admin):
    name, username = " ".join(name.split()), clean_username(username)
    if not 1 <= len(name) <= 60:
        raise AccountError("Name is required (max 60 characters).")
    if not re.fullmatch(r"[a-z0-9_.-]{3,30}", username):
        raise AccountError("Username must be 3-30 characters: letters, numbers, dot, dash or underscore.")
    check_new_password(password, confirm)
    password_hash = generate_password_hash(password)

    with db(write=True) as con:
        # Random names, so a new account can never open an old collection.
        collection = f"kb_{uuid.uuid4().hex}"
        if admin and not con.execute("SELECT 1 FROM users WHERE role = 'admin'").fetchone():
            collection = LEGACY_COLLECTION
        try:
            con.execute(
                "INSERT INTO users (name, username, password_hash, role, status, collection, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (name, username, password_hash, "admin" if admin else "user",
                 "approved" if admin else "pending", collection, time.time()),
            )
        except sqlite3.IntegrityError:
            raise AccountError("This username is already taken.", 409) from None


def signup(name, username, password, confirm):
    """Create a pending normal user. There is no way to ask for another role."""
    _create_user(name, username, password, confirm, admin=False)


def create_admin(username, password, confirm):
    """Used only by create_admin.py."""
    _create_user(username, username, password, confirm, admin=True)


# ---------------------------------------------------------------------------
# Login and sessions
# ---------------------------------------------------------------------------
# Checked for unknown usernames, so they take as long as a wrong password.
_DUMMY_HASH = generate_password_hash(secrets.token_hex(16))

STATUS_MESSAGES = {
    "pending": "Your account is waiting for admin approval.",
    "rejected": "Your signup request was rejected by the admin.",
    "blocked": "Your account is blocked. Contact the admin.",
}


def check_login(username, password):
    """Return the user, or raise AccountError."""
    username, now = clean_username(username)[:100], time.time()
    password = password[:MAX_PASSWORD + 1]

    # Count the attempt before checking it. Otherwise many requests sent at the
    # same time could all be checked before the lock starts.
    with db(write=True) as con:
        con.execute("DELETE FROM login_failures WHERE updated_at < ?", (now - 86400,))
        row = con.execute("SELECT * FROM login_failures WHERE username = ?", (username,)).fetchone()
        if row and row["locked_until"] > now:
            minutes = int((row["locked_until"] - now) // 60) + 1
            raise AccountError(f"Too many wrong passwords. Try again in {minutes} minute(s).", 429)
        count = 1 if row is None or row["locked_until"] else row["count"] + 1
        locked = count >= MAX_WRONG_PASSWORDS
        con.execute(
            "INSERT OR REPLACE INTO login_failures VALUES (?, ?, ?, ?)",
            (username, count, now + LOCK_SECONDS if locked else 0, now),
        )
        user = con.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()

    if not check_password_hash(user["password_hash"] if user else _DUMMY_HASH, password) or not user:
        if locked:
            raise AccountError(f"Too many wrong passwords. Try again in {LOCK_SECONDS // 60} minute(s).", 429)
        raise AccountError("Wrong username or password.", 401)

    with db(write=True) as con:
        con.execute("DELETE FROM login_failures WHERE username = ?", (username,))
    if user["status"] != "approved":
        raise AccountError(STATUS_MESSAGES[user["status"]], 403)
    return dict(user)


def _hash_token(token):
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user):
    """Return a new session token. Only its hash is stored."""
    token, now = secrets.token_urlsafe(32), time.time()
    with db(write=True) as con:
        con.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
        # The account may have been blocked or reset since the password check.
        added = con.execute(
            "INSERT INTO sessions SELECT ?, id, ? FROM users"
            " WHERE id = ? AND status = 'approved' AND password_hash = ?",
            (_hash_token(token), now + SESSION_HOURS * 3600, user["id"], user["password_hash"]),
        ).rowcount
    if not added:
        raise AccountError("Your account was changed. Log in again.", 401)
    return token


def session_user(token):
    """Return the logged-in user of a session token, or None."""
    with db() as con:
        row = con.execute(
            "SELECT users.* FROM sessions JOIN users ON users.id = sessions.user_id"
            " WHERE token_hash = ? AND expires_at > ? AND status = 'approved'",
            (_hash_token(token), time.time()),
        ).fetchone()
    return dict(row) if row else None


def end_session(token):
    with db(write=True) as con:
        con.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))


def is_active(user_id):
    with db() as con:
        return bool(con.execute(
            "SELECT 1 FROM users WHERE id = ? AND status = 'approved'", (user_id,)).fetchone())


def user_exists(user_id):
    with db() as con:
        return bool(con.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone())


def change_password(user, current, new, confirm):
    """Set a new password and end all sessions. Return the updated user."""
    if not check_password_hash(user["password_hash"], current[:MAX_PASSWORD + 1]):
        raise AccountError("The current password is wrong.")
    check_new_password(new, confirm)
    if new == current:
        raise AccountError("Choose a password that is different from the current one.")
    new_hash = generate_password_hash(new)
    with db(write=True) as con:
        changed = con.execute(
            "UPDATE users SET password_hash = ?, must_change = 0 WHERE id = ? AND password_hash = ?",
            (new_hash, user["id"], user["password_hash"]),
        ).rowcount
        if not changed:
            raise AccountError("Your account was changed. Log in again.", 401)
        con.execute("DELETE FROM sessions WHERE user_id = ?", (user["id"],))
    return {**user, "password_hash": new_hash, "must_change": 0}


# ---------------------------------------------------------------------------
# Admin actions
# ---------------------------------------------------------------------------
def _get(con, user_id):
    user = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if not user:
        raise AccountError("This user does not exist.", 404)
    return user


def _protect_last_admin(con, user):
    others = con.execute(
        "SELECT 1 FROM users WHERE role = 'admin' AND status = 'approved' AND id != ?", (user["id"],)
    ).fetchone()
    if user["role"] == "admin" and not others:
        raise AccountError("The last admin cannot be blocked or deleted.", 409)


# action -> (allowed current statuses, new status)
STATUS_ACTIONS = {
    "approve": (("pending", "rejected"), "approved"),
    "reject": (("pending",), "rejected"),
    "block": (("approved",), "blocked"),
    "unblock": (("blocked",), "approved"),
}


def set_status(user_id, action):
    allowed, status = STATUS_ACTIONS[action]
    with db(write=True) as con:
        user = _get(con, user_id)
        if user["status"] not in allowed:
            raise AccountError(f"Cannot {action} a user who is {user['status']}.", 409)
        if action == "block":
            _protect_last_admin(con, user)
        con.execute("UPDATE users SET status = ? WHERE id = ?", (status, user_id))
        if status != "approved":
            con.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
    return user["username"]


def reset_password(user_id):
    """Return (username, temporary password). It is stored only as a hash."""
    letters = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no look-alikes
    password = "".join(secrets.choice(letters) for _ in range(12))
    password_hash = generate_password_hash(password)
    with db(write=True) as con:
        user = _get(con, user_id)
        con.execute(
            "UPDATE users SET password_hash = ?, must_change = 1 WHERE id = ?", (password_hash, user_id))
        con.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
        con.execute("DELETE FROM login_failures WHERE username = ?", (user["username"],))
    return user["username"], password


def set_daily_limit(user_id, value):
    """Set the daily question limit; a blank value goes back to the default."""
    value = value.strip()
    if value and (not re.fullmatch(r"[0-9]{1,6}", value) or int(value) > MAX_DAILY_LIMIT):
        raise AccountError(f"The daily limit must be a whole number from 0 to {MAX_DAILY_LIMIT}.")
    with db(write=True) as con:
        user = _get(con, user_id)
        con.execute(
            "UPDATE users SET daily_limit = ? WHERE id = ?", (int(value) if value else None, user_id))
    return user["username"]


def delete_user(user_id):
    """Delete the account and return it. Its documents are listed for cleanup."""
    with db(write=True) as con:
        user = _get(con, user_id)
        _protect_last_admin(con, user)
        con.execute("INSERT OR IGNORE INTO cleanup VALUES ('collection', ?)", (user["collection"],))
        con.execute("DELETE FROM login_failures WHERE username = ?", (user["username"],))
        pdfs = [r["stored"] for r in con.execute("SELECT stored FROM pdfs WHERE user_id = ?", (user_id,))]
        con.executemany("INSERT OR IGNORE INTO pdf_cleanup VALUES (?)", [(p,) for p in pdfs])
        con.execute("DELETE FROM users WHERE id = ?", (user_id,))  # sessions, usage, pdfs and chats cascade
    flush_deleted()
    return {**user, "pdfs": pdfs}


def add_cleanup(kind, values):
    with db(write=True) as con:
        con.executemany("INSERT OR IGNORE INTO cleanup VALUES (?, ?)", [(kind, v) for v in values])


def list_cleanup(kind):
    with db() as con:
        return [r["value"] for r in con.execute("SELECT value FROM cleanup WHERE kind = ?", (kind,))]


def finish_cleanup(kind, value):
    with db(write=True) as con:
        con.execute("DELETE FROM cleanup WHERE kind = ? AND value = ?", (kind, value))


def list_users():
    """All users with today's question count, waiting ones first."""
    with db() as con:
        rows = con.execute(
            "SELECT users.*, COALESCE(count, 0) AS used FROM users"
            " LEFT JOIN user_usage ON user_id = id AND day = ?"
            " ORDER BY status != 'pending', role != 'admin', username",
            (user_day(),),
        ).fetchall()
    return [{**dict(r), "limit": _limit(r)} for r in rows]


def has_admin():
    with db() as con:
        return bool(con.execute("SELECT 1 FROM users WHERE role = 'admin'").fetchone())


# ---------------------------------------------------------------------------
# Daily limits
# ---------------------------------------------------------------------------
def user_day(now=None):
    return (now or datetime.now(USER_ZONE)).astimezone(USER_ZONE).date().isoformat()


def app_day(now=None):
    return (now or datetime.now(APP_ZONE)).astimezone(APP_ZONE).date().isoformat()


def app_limit_message(now=None):
    """The app-wide limit resets at midnight US Pacific time, so say when that is in India."""
    now = (now or datetime.now(APP_ZONE)).astimezone(APP_ZONE)
    midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), APP_ZONE)
    reset = midnight.astimezone(USER_ZONE)
    day = "" if reset.date() == now.astimezone(USER_ZONE).date() else " tomorrow"
    return f"The app has reached today's limit. Please try again after {reset:%I:%M %p} India time{day}.".replace(" 0", " ")


USER_LIMIT_MESSAGE = "You've reached today's limit. Please try again tomorrow."


def _limit(user):
    return USER_DAILY_QUESTIONS if user["daily_limit"] is None else user["daily_limit"]


def _count(con, table, where, args):
    row = con.execute(f"SELECT count FROM {table} WHERE {where}", args).fetchone()
    return row["count"] if row else 0


def reserve_question(user_id):
    """Count one question before the LLM call, or raise LimitReached.

    Checking and counting happen in one write transaction, so requests arriving
    together cannot pass the limit. Call refund_question if the LLM call fails.
    """
    days = user_day(), app_day()
    with db(write=True) as con:
        user = con.execute(
            "SELECT * FROM users WHERE id = ? AND status = 'approved'", (user_id,)).fetchone()
        if not user:
            raise AccountError("Log in again.", 401)
        if _count(con, "user_usage", "user_id = ? AND day = ?", (user_id, days[0])) >= _limit(user):
            raise LimitReached(USER_LIMIT_MESSAGE)
        if _count(con, "app_usage", "day = ?", (days[1],)) >= APP_DAILY_QUESTIONS:
            raise LimitReached(app_limit_message())
        con.execute(
            "INSERT INTO user_usage VALUES (?, ?, 1)"
            " ON CONFLICT (user_id, day) DO UPDATE SET count = count + 1", (user_id, days[0]))
        con.execute(
            "INSERT INTO app_usage VALUES (?, 1)"
            " ON CONFLICT (day) DO UPDATE SET count = count + 1", (days[1],))
    return days


def refund_question(user_id, days):
    with db(write=True) as con:
        con.execute(
            "UPDATE user_usage SET count = count - 1 WHERE user_id = ? AND day = ? AND count > 0",
            (user_id, days[0]))
        con.execute("UPDATE app_usage SET count = count - 1 WHERE day = ? AND count > 0", (days[1],))


def usage(user_id):
    with db() as con:
        user = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if not user:
            return {"used": 0, "limit": 0}
        used = _count(con, "user_usage", "user_id = ? AND day = ?", (user_id, user_day()))
        return {"used": used, "limit": _limit(user)}


def app_usage():
    with db() as con:
        return {"used": _count(con, "app_usage", "day = ?", (app_day(),)), "limit": APP_DAILY_QUESTIONS}
