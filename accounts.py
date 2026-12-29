"""
Accounts, login sessions and daily limits.

This module does not know about Flask or the documents, so create_admin.py can use
it without loading the embedding model.
"""

import hashlib
import hmac
import re
import secrets
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import psycopg
import werkzeug.security

from db import db, env, env_int

USER_DAILY_QUESTIONS = env_int("USER_DAILY_QUESTIONS", 80)
APP_DAILY_QUESTIONS = env_int("APP_DAILY_QUESTIONS", 450)
SESSION_HOURS = env_int("SESSION_HOURS", 12)

USER_ZONE = ZoneInfo("Asia/Kolkata")
APP_ZONE = ZoneInfo("America/Los_Angeles")  # Gemini resets its free quota here

MAX_WRONG_PASSWORDS = 5
LOCK_SECONDS = 15 * 60
MIN_PASSWORD, MAX_PASSWORD = 8, 200
MAX_DAILY_LIMIT = 100_000

# Attempts from one address, and signups of the whole app, before a pause.
SIGNUPS_PER_HOUR, APP_SIGNUPS_PER_HOUR = 10, 40
WRONG_LOGINS_PER_ADDRESS, ADDRESS_SECONDS = 25, 15 * 60


class AccountError(Exception):
    """A problem with a message that is safe to show in the UI."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class LimitReached(AccountError):
    def __init__(self, message):
        super().__init__(message, 429)


# Each password check needs 32 MB for a moment, so only one runs at a time.
_hashing = threading.Lock()


def generate_password_hash(password):
    with _hashing:
        return werkzeug.security.generate_password_hash(password)


def check_password_hash(password_hash, password):
    with _hashing:
        return werkzeug.security.check_password_hash(password_hash, password)


def _count_attempt(kind, address, limit, seconds):
    """Count an attempt. Return False if there were too many."""
    who = hmac.new(env("SECRET_KEY").encode(), address.encode(), "sha256").hexdigest()[:32]
    now = time.time()
    with db() as con:
        con.execute("DELETE FROM attempts WHERE reset_at < %s", (now,))
        count = con.execute(
            "INSERT INTO attempts AS a VALUES (%s, %s, 1, %s)"
            " ON CONFLICT (kind, who) DO UPDATE SET count = a.count + 1 RETURNING count",
            (kind, who, now + seconds)).fetchone()["count"]
    return count <= limit


def _forgive_attempt(kind, address):
    who = hmac.new(env("SECRET_KEY").encode(), address.encode(), "sha256").hexdigest()[:32]
    with db() as con:
        con.execute("UPDATE attempts SET count = count - 1 WHERE kind = %s AND who = %s", (kind, who))


# ---------------------------------------------------------------------------
# Creating accounts and passwords
# ---------------------------------------------------------------------------
def clean_username(username):
    return username.replace("\0", "").strip().lower()


def check_new_password(password, confirm):
    if len(password) < MIN_PASSWORD:
        raise AccountError(f"Password must have at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise AccountError(f"Password is too long (max {MAX_PASSWORD} characters).")
    if password != confirm:
        raise AccountError("The two passwords do not match.")


def _create_user(name, username, password, confirm, admin):
    name, username = " ".join(name.replace("\0", "").split()), clean_username(username)
    if not 1 <= len(name) <= 60:
        raise AccountError("Name is required (max 60 characters).")
    if not re.fullmatch(r"[a-z0-9_.-]{3,30}", username):
        raise AccountError("Username must be 3-30 characters: letters, numbers, dot, dash or underscore.")
    check_new_password(password, confirm)
    password_hash = generate_password_hash(password)

    try:
        with db() as con:
            con.execute(
                "INSERT INTO users (name, username, password_hash, role, status, created_at)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                (name, username, password_hash, "admin" if admin else "user",
                 "approved" if admin else "pending", time.time()))
    except psycopg.errors.UniqueViolation:
        raise AccountError("This username is already taken.", 409) from None


def signup(name, username, password, confirm, address):
    """Create a pending normal user. There is no way to ask for another role."""
    if not _count_attempt("signup", address, SIGNUPS_PER_HOUR, 3600):
        raise AccountError("Too many signups from this network. Try again in an hour.", 429)
    if not _count_attempt("signup", "whole app", APP_SIGNUPS_PER_HOUR, 3600):
        raise AccountError("Too many signups right now. Try again in an hour.", 429)
    _create_user(name, username, password, confirm, admin=False)


def create_admin(username, password, confirm):
    """Used only by create_admin.py."""
    _create_user(username, username, password, confirm, admin=True)


# ---------------------------------------------------------------------------
# Login and sessions
# ---------------------------------------------------------------------------
# Checked for unknown usernames, so they take as long as a wrong password.
# Made once with the same settings as real ones; nobody knows its password.
_DUMMY_HASH = "scrypt:32768:8:1$" + secrets.token_hex(8) + "$" + secrets.token_hex(64)

STATUS_MESSAGES = {
    "pending": "Your account is waiting for admin approval.",
    "rejected": "Your signup request was rejected by the admin.",
    "blocked": "Your account is blocked. Contact the admin.",
}


def check_login(username, password, address):
    """Return the user, or raise AccountError."""
    username, now = clean_username(username)[:100], time.time()
    password = password[:MAX_PASSWORD + 1]
    if not _count_attempt("login", address, WRONG_LOGINS_PER_ADDRESS, ADDRESS_SECONDS):
        raise AccountError("Too many wrong logins from this network. Try again in 15 minutes.", 429)

    # Count the attempt before checking it. Otherwise many requests sent at the
    # same time could all be checked before the lock starts.
    with db(write=True, lock=f"login:{username}") as con:
        con.execute("DELETE FROM login_failures WHERE updated_at < %s", (now - 86400,))
        row = con.execute("SELECT * FROM login_failures WHERE username = %s", (username,)).fetchone()
        if row and row["locked_until"] > now:
            minutes = int((row["locked_until"] - now) // 60) + 1
            raise AccountError(f"Too many wrong passwords. Try again in {minutes} minute(s).", 429)
        count = 1 if row is None or row["locked_until"] else row["count"] + 1
        locked = count >= MAX_WRONG_PASSWORDS
        con.execute(
            "INSERT INTO login_failures VALUES (%s, %s, %s, %s) ON CONFLICT (username) DO UPDATE"
            " SET count = excluded.count, locked_until = excluded.locked_until, updated_at = excluded.updated_at",
            (username, count, now + LOCK_SECONDS if locked else 0, now),
        )
        user = con.execute("SELECT * FROM users WHERE username = %s", (username,)).fetchone()

    if not check_password_hash(user["password_hash"] if user else _DUMMY_HASH, password) or not user:
        if locked:
            raise AccountError(f"Too many wrong passwords. Try again in {LOCK_SECONDS // 60} minute(s).", 429)
        raise AccountError("Wrong username or password.", 401)

    with db(write=True) as con:
        con.execute("DELETE FROM login_failures WHERE username = %s", (username,))
    _forgive_attempt("login", address)  # only wrong logins count
    if user["status"] != "approved":
        raise AccountError(STATUS_MESSAGES[user["status"]], 403)
    return dict(user)


def _hash_token(token):
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(user):
    """Return a new session token. Only its hash is stored."""
    token, now = secrets.token_urlsafe(32), time.time()
    with db(write=True) as con:
        con.execute("DELETE FROM sessions WHERE expires_at < %s", (now,))
        # The account may have been blocked or reset since the password check.
        added = con.execute(
            "INSERT INTO sessions SELECT %s, id, %s::double precision FROM users"
            " WHERE id = %s AND status = 'approved' AND password_hash = %s FOR SHARE",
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
            " WHERE token_hash = %s AND expires_at > %s AND status = 'approved'",
            (_hash_token(token), time.time()),
        ).fetchone()
    return dict(row) if row else None


def end_session(token):
    with db(write=True) as con:
        con.execute("DELETE FROM sessions WHERE token_hash = %s", (_hash_token(token),))


def is_active(user_id):
    with db() as con:
        return bool(con.execute(
            "SELECT 1 FROM users WHERE id = %s AND status = 'approved'", (user_id,)).fetchone())


def user_exists(user_id):
    with db() as con:
        return bool(con.execute("SELECT 1 FROM users WHERE id = %s", (user_id,)).fetchone())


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
            "UPDATE users SET password_hash = %s, must_change = FALSE WHERE id = %s AND password_hash = %s",
            (new_hash, user["id"], user["password_hash"]),
        ).rowcount
        if not changed:
            raise AccountError("Your account was changed. Log in again.", 401)
        con.execute("DELETE FROM sessions WHERE user_id = %s", (user["id"],))
    return {**user, "password_hash": new_hash, "must_change": False}


# ---------------------------------------------------------------------------
# Admin actions
# ---------------------------------------------------------------------------
def _get(con, user_id):
    user_id = min(user_id, 2 ** 62)  # larger numbers are not valid ids
    user = con.execute("SELECT * FROM users WHERE id = %s", (user_id,)).fetchone()
    if not user:
        raise AccountError("This user does not exist.", 404)
    return user


def _protect_last_admin(con, user):
    others = con.execute(
        "SELECT 1 FROM users WHERE role = 'admin' AND status = 'approved' AND id != %s", (user["id"],)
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
    with db(write=True, lock="admins") as con:
        user = _get(con, user_id)
        if user["status"] not in allowed:
            raise AccountError(f"Cannot {action} a user who is {user['status']}.", 409)
        if action == "block":
            _protect_last_admin(con, user)
        con.execute("UPDATE users SET status = %s WHERE id = %s", (status, user_id))
        if status != "approved":
            con.execute("DELETE FROM sessions WHERE user_id = %s", (user_id,))
    return user["username"]


def reset_password(user_id):
    """Return (username, temporary password). It is stored only as a hash."""
    letters = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no look-alikes
    password = "".join(secrets.choice(letters) for _ in range(12))
    password_hash = generate_password_hash(password)
    with db(write=True) as con:
        user = _get(con, user_id)
        con.execute(
            "UPDATE users SET password_hash = %s, must_change = TRUE WHERE id = %s", (password_hash, user_id))
        con.execute("DELETE FROM sessions WHERE user_id = %s", (user_id,))
        con.execute("DELETE FROM login_failures WHERE username = %s", (user["username"],))
    return user["username"], password


def set_daily_limit(user_id, value):
    """Set the daily question limit; a blank value goes back to the default."""
    value = value.strip()
    if value and (not re.fullmatch(r"[0-9]{1,6}", value) or int(value) > MAX_DAILY_LIMIT):
        raise AccountError(f"The daily limit must be a whole number from 0 to {MAX_DAILY_LIMIT}.")
    with db(write=True) as con:
        user = _get(con, user_id)
        con.execute(
            "UPDATE users SET daily_limit = %s WHERE id = %s", (int(value) if value else None, user_id))
    return user["username"]


def delete_user(user_id):
    """Delete the account with everything that belongs to it: sessions, usage, chats,
    documents and queued files. Its PDFs are listed for deletion by the database."""
    with db(write=True, lock="admins") as con:
        user = _get(con, user_id)
        _protect_last_admin(con, user)
        con.execute("DELETE FROM login_failures WHERE username = %s", (user["username"],))
        con.execute("DELETE FROM users WHERE id = %s", (user_id,))
    return user


def list_users():
    """All users with today's question count, waiting ones first."""
    with db() as con:
        rows = con.execute(
            "SELECT users.*, COALESCE(count, 0) AS used,"
            " (SELECT COUNT(*) FROM files WHERE files.user_id = users.id AND active) AS pdfs FROM users"
            " LEFT JOIN user_usage ON user_id = id AND day = %s"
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
    with db(write=True, lock="usage") as con:
        user = con.execute(
            "SELECT * FROM users WHERE id = %s AND status = 'approved'", (user_id,)).fetchone()
        if not user:
            raise AccountError("Log in again.", 401)
        if _count(con, "user_usage", "user_id = %s AND day = %s", (user_id, days[0])) >= _limit(user):
            raise LimitReached(USER_LIMIT_MESSAGE)
        if _count(con, "app_usage", "day = %s", (days[1],)) >= APP_DAILY_QUESTIONS:
            raise LimitReached(app_limit_message())
        con.execute(
            "INSERT INTO user_usage AS u VALUES (%s, %s, 1)"
            " ON CONFLICT (user_id, day) DO UPDATE SET count = u.count + 1", (user_id, days[0]))
        con.execute(
            "INSERT INTO app_usage AS a VALUES (%s, 1)"
            " ON CONFLICT (day) DO UPDATE SET count = a.count + 1", (days[1],))
    return days


def refund_question(user_id, days):
    with db(write=True, lock="usage") as con:
        con.execute(
            "UPDATE user_usage SET count = count - 1 WHERE user_id = %s AND day = %s AND count > 0",
            (user_id, days[0]))
        con.execute("UPDATE app_usage SET count = count - 1 WHERE day = %s AND count > 0", (days[1],))


def usage(user_id):
    with db() as con:
        user = con.execute(
            "SELECT daily_limit, COALESCE(count, 0) AS used FROM users"
            " LEFT JOIN user_usage ON user_id = id AND day = %s WHERE id = %s", (user_day(), user_id)).fetchone()
    return {"used": user["used"], "limit": _limit(user)} if user else {"used": 0, "limit": 0}


def app_usage():
    with db() as con:
        return {"used": _count(con, "app_usage", "day = %s", (app_day(),)), "limit": APP_DAILY_QUESTIONS}
