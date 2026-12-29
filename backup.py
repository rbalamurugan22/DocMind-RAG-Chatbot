"""
Copy the cloud data to this PC. Supabase's free plan has no automatic backup.

    .\\venv\\Scripts\\python.exe backup.py                      make a backup
    .\\venv\\Scripts\\python.exe backup.py restore FOLDER       put it into an EMPTY project

It needs DATABASE_URL, SUPABASE_URL and SUPABASE_SECRET_KEY in a .env file next to
this script. A backup contains the users' documents and chats: keep it private.
"""

import json
import os
import shutil
import sys
import time

import psycopg

import storage
from db import BASE_DIR, DB_SCHEMA, connection_settings, db, env, init_db, required

FOLDER = env("BACKUP_DIR", os.path.join(BASE_DIR, "backups"))
# Parents first. Login sessions and counters of wrong logins are not needed.
TABLES = {"users": "", "user_usage": "", "app_usage": "", "files": "WHERE state != 'uploading'",
          "chunks": "", "chats": "", "messages": "", "sources": ""}


def older_copy(name):
    """PDFs never change, so one from an older backup saves a download."""
    for folder in sorted(os.listdir(FOLDER), reverse=True):
        path = os.path.join(FOLDER, folder, "pdfs", name)
        if not folder.endswith(".unfinished") and os.path.isfile(path):
            return path
    return None


def backup():
    os.makedirs(FOLDER, exist_ok=True)
    target = os.path.join(FOLDER, time.strftime("docmind-%Y-%m-%d-%H%M%S"))
    work = target + ".unfinished"  # renamed at the end, so a broken backup is recognised
    os.makedirs(os.path.join(work, "pdfs"))
    info = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": {}, "columns": {}, "missing_pdfs": []}
    # A separate connection: large tables may take longer than the app's time limit.
    with psycopg.connect(**{**connection_settings(required("DATABASE_URL")), "autocommit": False}) as con:
        con.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")  # one moment for all tables
        con.execute(f"SET LOCAL search_path TO {DB_SCHEMA}, extensions")
        for table, where in TABLES.items():
            columns = [r["column_name"] for r in con.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_schema = %s AND table_name = %s"
                " ORDER BY ordinal_position", (DB_SCHEMA, table))]
            info["columns"][table] = columns
            cursor = con.cursor()
            with open(os.path.join(work, table + ".copy"), "wb") as f, \
                    cursor.copy(f"COPY (SELECT {', '.join(columns)} FROM {table} {where}) TO STDOUT") as copy:
                for block in copy:
                    f.write(block)
            info["rows"][table] = cursor.rowcount
        names = [r["stored"] for r in con.execute(
            "SELECT stored FROM files WHERE stored IS NOT NULL AND state != 'uploading'")]
    for name in names:
        path, old = os.path.join(work, "pdfs", name), older_copy(name)
        if old:
            shutil.copyfile(old, path)
            continue
        data = storage.load(name)
        if data is None:
            info["missing_pdfs"].append(name)  # deleted by its user a moment ago
            continue
        with open(path, "wb") as f:
            f.write(data)
    with open(os.path.join(work, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    os.rename(work, target)
    print(f"Backup saved: {target}")
    print(f"{info['rows']['users']} users, {info['rows']['chats']} chats, {len(names) - len(info['missing_pdfs'])} PDFs.")
    if info["missing_pdfs"]:
        print(f"{len(info['missing_pdfs'])} PDFs were deleted while the backup was running.")


def restore(folder):
    with open(os.path.join(folder, "info.json")) as f:
        info = json.load(f)
    init_db()
    storage.init_bucket()
    with db() as con:
        if con.execute("SELECT 1 FROM users LIMIT 1").fetchone():
            sys.exit("This database already has users. A backup can only be restored into an empty project.")
    # PDFs first: if this stops halfway, the database is still empty and it can be repeated.
    pdfs = os.listdir(os.path.join(folder, "pdfs"))
    for name in pdfs:
        with open(os.path.join(folder, "pdfs", name), "rb") as f:
            storage.save(name, f.read())
    with db(write=True) as con:
        con.execute("SET LOCAL statement_timeout TO 0")
        for table in TABLES:
            columns = info["columns"][table]
            with open(os.path.join(folder, table + ".copy"), "rb") as f, \
                    con.cursor().copy(f"COPY {table} ({', '.join(columns)}) FROM STDIN") as copy:
                while block := f.read(1024 * 1024):
                    copy.write(block)
            for column in {"id", "seq"} & set(columns):  # new rows continue after the restored numbers
                name = con.execute("SELECT pg_get_serial_sequence(%s, %s) AS s", (f"{DB_SCHEMA}.{table}", column)).fetchone()["s"]
                if name:
                    con.execute(f"SELECT setval(%s, (SELECT COALESCE(MAX({column}), 0) + 1 FROM {table}), false)", (name,))
    print(f"Restored: {info['rows']['users']} users, {info['rows']['chats']} chats, {len(pdfs)} PDFs.")


if __name__ == "__main__":
    print(f"Project: {connection_settings(required('DATABASE_URL'))['user'].rpartition('.')[2]}")
    if sys.argv[1:2] == ["restore"] and len(sys.argv) == 3:
        restore(sys.argv[2])
    elif len(sys.argv) == 1:
        backup()
    else:
        sys.exit(__doc__)
