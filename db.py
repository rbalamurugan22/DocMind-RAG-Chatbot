"""
Settings and the Postgres database (Supabase).

All tables are in a private schema that the public Supabase API does not serve.
Row level security is on without any policy, so only this server's own database
login can read them. Everything that must survive a restart is stored here: the
server's disk is empty after every restart.
"""

import hashlib
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager

from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Only for running on a PC. Real environment variables win over this file.
load_dotenv(os.path.join(BASE_DIR, ".env"))


def env(name, default=""):
    """Read a setting; blank values fall back to the default."""
    return (os.getenv(name) or "").strip() or default


def env_int(name, default):
    """Read a whole-number setting that must be at least 1."""
    value = env(name, str(default))
    if not value.isdecimal() or int(value) < 1:
        raise SystemExit(f"{name} must be a whole number of 1 or more.")
    return int(value)


def required(name):
    value = env(name)
    if not value:
        raise SystemExit(f"The environment variable {name} is missing.")
    return value


DB_SCHEMA = env("DB_SCHEMA", "docmind")
if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", DB_SCHEMA):
    raise SystemExit("DB_SCHEMA may only have small letters, numbers and underscores.")
# The free pooler allows 15 connections in total. Two copies of the app run during a
# deploy, and create_admin.py or backup.py may be used at the same time.
MAX_CONNECTIONS = env_int("DB_CONNECTIONS", 5)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,  -- never reused
    name          TEXT NOT NULL,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('user', 'admin')),
    status        TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'blocked')),
    must_change   BOOLEAN NOT NULL DEFAULT FALSE,
    daily_limit   INTEGER,                            -- NULL means the default limit
    last_served   DOUBLE PRECISION NOT NULL DEFAULT 0, -- when indexing last took a file of this user
    created_at    DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id    BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_of_user ON sessions (user_id);
CREATE TABLE IF NOT EXISTS user_usage (
    user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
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
    locked_until DOUBLE PRECISION NOT NULL,
    updated_at   DOUBLE PRECISION NOT NULL
);
-- Repeated signups and logins. "who" is a keyed hash of the address, never the address.
CREATE TABLE IF NOT EXISTS attempts (
    kind     TEXT NOT NULL,
    who      TEXT NOT NULL,
    count    INTEGER NOT NULL,
    reset_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (kind, who)
);
-- Running copies of the app. Work of a copy that stopped is taken over or marked.
CREATE TABLE IF NOT EXISTS instances (
    id      TEXT PRIMARY KEY,
    seen_at TIMESTAMPTZ NOT NULL
);
-- Uploaded PDFs: the queue, its results, and the documents. A file is used for
-- answers only while "active" is true, which is set when all of it is saved.
CREATE TABLE IF NOT EXISTS files (
    id                 TEXT PRIMARY KEY,               -- random
    seq                BIGINT GENERATED ALWAYS AS IDENTITY,
    user_id            BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    file_hash          TEXT NOT NULL,
    filename           TEXT NOT NULL,
    size               BIGINT NOT NULL,
    stored             TEXT UNIQUE,                    -- path in the private bucket
    state              TEXT NOT NULL CHECK (state IN ('uploading', 'queued', 'indexing', 'ready', 'error')),
    active             BOOLEAN NOT NULL DEFAULT FALSE,
    listed             BOOLEAN NOT NULL DEFAULT TRUE,  -- still shown as an upload result
    status             TEXT CHECK (status IN ('added', 'replaced', 'duplicate')),
    indexed_as         TEXT,
    error              TEXT,
    page               INTEGER NOT NULL DEFAULT 0,     -- pages that are completely saved
    total_pages        INTEGER NOT NULL DEFAULT 0,
    pages_without_text INTEGER NOT NULL DEFAULT 0,
    chunks_added       INTEGER NOT NULL DEFAULT 0,
    worker             TEXT,                           -- the app copy that works on it
    attempts           INTEGER NOT NULL DEFAULT 0,     -- starts without any progress
    not_before         DOUBLE PRECISION NOT NULL DEFAULT 0,
    finished_at        DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS files_of_user ON files (user_id);
CREATE INDEX IF NOT EXISTS files_open ON files (state) WHERE state IN ('uploading', 'queued', 'indexing');
CREATE UNIQUE INDEX IF NOT EXISTS files_active_hash ON files (user_id, file_hash) WHERE active;
CREATE UNIQUE INDEX IF NOT EXISTS files_active_name ON files (user_id, filename) WHERE active;
CREATE TABLE IF NOT EXISTS chunks (
    id        BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id   BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    file_id   TEXT NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    page      INTEGER NOT NULL,
    text      TEXT NOT NULL,
    words     INTEGER NOT NULL,
    keywords  TSVECTOR NOT NULL,
    embedding extensions.halfvec(384) NOT NULL
);
-- Each search reads all chunks of one user, so it is exact and needs no vector index.
CREATE INDEX IF NOT EXISTS chunks_of_user ON chunks (user_id);
CREATE INDEX IF NOT EXISTS chunks_of_file ON chunks (file_id);
-- PDFs that must still be deleted from the bucket; retried until it works.
CREATE TABLE IF NOT EXISTS pdf_cleanup (
    stored     TEXT PRIMARY KEY,
    not_before DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS chats (
    id         TEXT PRIMARY KEY,                      -- random
    user_id    BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL              -- time of the last question
);
CREATE INDEX IF NOT EXISTS chats_of_user ON chats (user_id, updated_at, id);
CREATE TABLE IF NOT EXISTS messages (
    id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    chat_id    TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    error      TEXT,                                  -- why the answer is missing or incomplete
    status     TEXT NOT NULL CHECK (status IN ('writing', 'done', 'failed')),
    worker     TEXT,                                  -- the app copy that writes the answer
    created_at DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_of_chat ON messages (chat_id, id);
CREATE TABLE IF NOT EXISTS sources (
    id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    message_id BIGINT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    file_hash  TEXT NOT NULL,
    filename   TEXT NOT NULL,
    page       INTEGER NOT NULL,
    snippet    TEXT                                   -- NULL after the PDF was removed
);
CREATE INDEX IF NOT EXISTS sources_of_message ON sources (message_id);

-- Whenever a file row goes away (replace, Clear, deleted user, failed upload), its
-- PDF is listed for deletion in the same transaction. No PDF is ever forgotten.
CREATE OR REPLACE FUNCTION forget_pdf() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' OR NEW.stored IS NULL THEN
        -- An upload that is still running could finish after the deletion, so wait.
        EXECUTE format('INSERT INTO %I.pdf_cleanup VALUES ($1, $2) ON CONFLICT DO NOTHING', TG_TABLE_SCHEMA)
            USING OLD.stored, CASE WHEN OLD.state = 'uploading' THEN extract(epoch FROM now()) + 600 ELSE 0 END;
    END IF;
    RETURN NULL;
END $$;
CREATE OR REPLACE TRIGGER forget_pdf AFTER DELETE OR UPDATE OF stored ON files
    FOR EACH ROW WHEN (OLD.stored IS NOT NULL) EXECUTE FUNCTION forget_pdf();
"""


def connection_settings(url):
    """Split a database URL. Unlike the standard parser, this also accepts a password
    with symbols such as @ or # that were pasted without encoding."""
    m = re.fullmatch(r"postgres(?:ql)?://([^:/@]+):(.*)@([^@:/]+)(?::(\d+))?/([^?/]+)(?:\?.*)?", url)
    if not m:
        raise SystemExit("DATABASE_URL is not a valid Postgres address (postgresql://user:password@host:5432/postgres).")
    user, password, host, port, name = m.groups()
    if re.search(r"%[0-9A-Fa-f]{2}", password):
        from urllib.parse import unquote
        password = unquote(password)
    return {"host": host, "port": port or "5432", "user": user, "password": password, "dbname": name,
            "sslmode": "require", "connect_timeout": 20, "application_name": "docmind",
            "keepalives_idle": 30, "row_factory": dict_row, "autocommit": True}


def _configure(con):
    con.execute(f"SET search_path TO {DB_SCHEMA}, extensions")
    con.execute("SET statement_timeout TO '60s'")


def _check(con):
    # An idle connection may have been closed by the other side. One that was used
    # a moment ago does not need the extra round trip.
    if time.monotonic() - getattr(con, "used_at", 0) > 20:
        ConnectionPool.check_connection(con)


_pool = None
_pool_lock = threading.Lock()


def pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            settings = connection_settings(required("DATABASE_URL"))
            _pool = ConnectionPool(
                kwargs=settings, min_size=1, max_size=MAX_CONNECTIONS, timeout=30, max_idle=300,
                configure=_configure, check=_check, open=True)
    return _pool


@contextmanager
def db(write=False, lock=None):
    """A connection. With write=True, everything inside is one transaction. "lock"
    is a name: only one transaction with the same name runs at a time, also across
    several copies of the app, so check-then-update is safe."""
    with pool().connection() as con:
        try:
            if write:
                with con.transaction():
                    if lock:
                        con.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"{DB_SCHEMA}:{lock}",))
                    yield con
            else:
                yield con
        finally:
            con.used_at = time.monotonic()


def init_db():
    """Create the tables. Does nothing if they are up to date, because creating them
    again would block a copy of the app that is running."""
    version = "docmind " + hashlib.sha256(SCHEMA.encode()).hexdigest()[:16]
    with db(write=True, lock="schema") as con:
        found = con.execute(
            "SELECT obj_description(oid, 'pg_namespace') AS version FROM pg_namespace WHERE nspname = %s",
            (DB_SCHEMA,)).fetchone()
        if found and found["version"] == version:
            return
        con.execute("CREATE SCHEMA IF NOT EXISTS extensions")
        con.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions")
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {DB_SCHEMA}")
        con.execute(SCHEMA)
        # Nobody but this login: not the public API roles, and no row even if a
        # permission is given by mistake later.
        for row in con.execute("SELECT tablename FROM pg_tables WHERE schemaname = %s", (DB_SCHEMA,)).fetchall():
            con.execute(f'ALTER TABLE {DB_SCHEMA}."{row["tablename"]}" ENABLE ROW LEVEL SECURITY')
        con.execute(f"COMMENT ON SCHEMA {DB_SCHEMA} IS '{version}'")
        for role in ("PUBLIC", "anon", "authenticated", "service_role"):
            if role == "PUBLIC" or con.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone():
                con.execute(f"REVOKE ALL ON SCHEMA {DB_SCHEMA} FROM {role}")
                for kind in ("TABLES", "SEQUENCES", "FUNCTIONS"):
                    con.execute(f"REVOKE ALL ON ALL {kind} IN SCHEMA {DB_SCHEMA} FROM {role}")


# ---------------------------------------------------------------------------
# Running copies of the app
# ---------------------------------------------------------------------------
INSTANCE = uuid.uuid4().hex
LEASE = env_int("LEASE_SECONDS", 60)  # a copy that was not seen for so long has stopped
ALIVE = f"SELECT id FROM instances WHERE seen_at > now() - interval '{LEASE} seconds'"


def heartbeat():
    with db() as con:
        con.execute(
            "INSERT INTO instances VALUES (%s, now()) ON CONFLICT (id) DO UPDATE SET seen_at = now()", (INSTANCE,))


def sign_off():
    """Give unfinished work back at once when the app is stopped normally."""
    with db() as con:
        con.execute("DELETE FROM instances WHERE id = %s", (INSTANCE,))
