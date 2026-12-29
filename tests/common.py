"""Shared by the tests: a real server process with a fake LLM, connected to the
Supabase TEST project from .env.cloud (TEST_DATABASE_URL, TEST_SUPABASE_URL,
TEST_SUPABASE_SECRET_KEY). Every run uses its own new schema and bucket and deletes
them at the end, so nothing else in that project is touched."""

import hashlib
import json
import os
import random
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import psycopg
import requests
from dotenv import dotenv_values

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="docmind-test-")
LOG, HOLD, STOP = (os.path.join(TMP, n) for n in ("log.jsonl", "hold", "stop"))
keys = dotenv_values(os.path.join(ROOT, ".env.cloud"))
RUN = secrets.token_hex(6)
os.environ.update(
    DATABASE_URL=keys["TEST_DATABASE_URL"], SUPABASE_URL=keys["TEST_SUPABASE_URL"],
    SUPABASE_SECRET_KEY=keys["TEST_SUPABASE_SECRET_KEY"],
    DB_SCHEMA=f"test_{RUN}", STORAGE_BUCKET=f"test-{RUN}", TEST_DIR=TMP, BACKUP_DIR=os.path.join(TMP, "backups"),
    SECRET_KEY="test-only-" * 4, HOST="127.0.0.1", ALLOW_HTTP="for-local-tests", CLIENT_IP_HEADER="CF-Connecting-IP",
    LEASE_SECONDS="8", DB_CONNECTIONS="3", LLM_PROVIDER="gemini",
    USER_DAILY_QUESTIONS="80", APP_DAILY_QUESTIONS="450", MAX_PDFS_PER_USER="10", MAX_UPLOAD_MB="10",
    MAX_PAGES_PER_PDF="200", MAX_STORAGE_MB_PER_USER="3", MAX_APP_STORAGE_MB="900", MAX_DATABASE_MB="400",
    PYTHONIOENCODING="utf-8",
)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


os.environ["PORT"] = free_port()
URL = f"http://127.0.0.1:{os.environ['PORT']}"
sys.path.insert(0, ROOT)

import create_admin  # noqa: E402
import db as database  # noqa: E402
import storage  # noqa: E402

PASSWORD = "correct horse"
NOT_FOUND = "I couldn't find that in the documents."
USER_LIMIT = "You've reached today's limit. Please try again tomorrow."


def make_pdf(*pages, padding=0):
    """Build a small PDF with one text line per page."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET" if text else ""
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 2000 800] /Contents {5 + 2 * i} 0 R"
                       " /Resources << /Font << /F1 3 0 R >> >> >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    if padding:
        objects.append(f"<< /Length {padding} >>\nstream\n{'x' * padding}\nendstream")
    out, offsets = b"%PDF-1.4\n", []
    for n, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{obj}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


_con = None


def sql(query, *args):
    """Run a query in the schema of this test run."""
    global _con
    if _con is None or _con.closed:
        _con = psycopg.connect(**{**database.connection_settings(os.environ["DATABASE_URL"]),
                                  "row_factory": psycopg.rows.tuple_row})
        _con.execute(f"SET search_path TO {database.DB_SCHEMA}, extensions")
    cursor = _con.execute(query.replace("?", "%s") if args else query, args or None)
    return cursor.fetchall() if cursor.description else []


def in_database(text):
    """Return the tables that contain a text anywhere."""
    tables = [r[0] for r in sql("SELECT tablename FROM pg_tables WHERE schemaname = ?", database.DB_SCHEMA)]
    return [t for t in tables if sql(f"SELECT 1 FROM {t} t WHERE t::text LIKE ? LIMIT 1", f"%{text}%")]


def file_hash(data):
    return hashlib.sha256(data).hexdigest()


def bucket_files(bucket=storage.BUCKET):
    r = storage._call("POST", f"/object/list/{bucket}", json={"prefix": "", "limit": 1000})
    return {f["name"] for f in r.json()}


def user_id(username):
    return sql("SELECT id FROM users WHERE username = ?", username)[0][0]


def log_events(kind):
    if not os.path.exists(LOG):
        return []
    with open(LOG, encoding="utf-8") as f:
        return [e for e in map(json.loads, f) if e["event"] == kind]


class Client:
    def __init__(self, address=None):
        self.http = requests.Session()
        # Every test client has its own address, as different people would.
        self.http.headers["CF-Connecting-IP"] = address or ".".join(["10", *(str(random.randrange(256)) for _ in range(3))])

    def token(self, path="/login"):
        page = self.http.get(URL + path).text
        return re.search(r'name="csrf-token" content="([^"]+)"', page).group(1)

    def form(self, path, page="/login", **data):
        return self.http.post(
            URL + path, data={"csrf_token": self.token(page), **data}, allow_redirects=False)

    def login(self, username, password=PASSWORD):
        r = self.form("/login", username=username, password=password)
        if r.status_code == 302:
            self.csrf = self.token("/")
        return r

    def signup(self, username, /, **extra):
        data = {"name": username.title(), "username": username, "password": PASSWORD, "confirm": PASSWORD}
        return self.form("/signup", "/signup", **{**data, **extra})

    def admin(self, action, username, **data):
        target = username if isinstance(username, int) else user_id(username)
        return self.form(f"/admin/users/{target}/{action}", "/admin", **data)

    def api(self, method, path, **kw):
        return self.http.request(
            method, URL + path, headers={"X-CSRF-Token": self.csrf}, allow_redirects=False, **kw)

    def upload(self, **files):
        """upload(name=bytes): the name gets a .pdf ending."""
        return self.api("POST", "/upload", files=[("files", (f"{n}.pdf", d)) for n, d in files.items()])

    def docs(self):
        return self.api("GET", "/documents").json()

    def wait(self, seconds=120):
        for _ in range(seconds * 5):
            data = self.docs()
            if all(j["state"] in ("ready", "error") for j in data["jobs"]):
                return data
            time.sleep(0.2)
        raise AssertionError(f"Indexing did not finish: {data}")

    def ask(self, question, **extra):
        r = self.api("POST", "/chat", json={"question": question, **extra})
        if r.headers["Content-Type"].startswith("application/x-ndjson"):
            r.events = [json.loads(line) for line in r.text.splitlines()]
            r.json = lambda: r.events[-1]
        return r

    def chats(self, **params):
        return self.api("GET", "/chats", params=params).json()

    def chat(self, chat_id, **params):
        return self.api("GET", f"/chats/{chat_id}", params=params).json()

    def finished(self, chat_id, seconds=20):
        """Wait until no answer of this chat is being written. Return its messages."""
        for _ in range(seconds * 5):
            messages = self.chat(chat_id)["messages"]
            if not any(m["writing"] for m in messages):
                return messages
            time.sleep(0.2)
        raise AssertionError("The answer was not finished")

    def leave(self, question, **extra):
        """Ask, and close the connection after the first words. Return the chat id."""
        with self.api("POST", "/chat", json={"question": question, **extra}, stream=True) as r:
            return json.loads(next(r.iter_lines()))["chat"]["id"]

    def pdf(self, data, **kw):
        return self.api("GET", f"/pdf/{file_hash(data)}", **kw)

    def used(self):
        return self.docs()["usage"]["used"]


server = None


class hold:
    """While this is open, "slow" files and HOLDPAGE pages wait instead of being indexed."""

    def __enter__(self):
        open(HOLD, "w").close()
        return self

    def __exit__(self, *_):
        if os.path.exists(HOLD):
            os.remove(HOLD)


def run_server(**env):
    with open(os.path.join(TMP, "server.log"), "a") as out:
        return subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "tests", "fake_server.py")],
            stdout=out, stderr=out, cwd=TMP, env={**os.environ, **env})


def start_server():
    global server
    server = run_server()
    wait_for_server(server, URL)


def wait_for_server(process, url):
    for _ in range(600):
        if process.poll() is not None:
            raise AssertionError("Server stopped:\n" + server_log())
        try:
            requests.get(url + "/login", timeout=5)
            return
        except requests.RequestException:
            time.sleep(0.3)
    raise AssertionError("Server did not start:\n" + server_log())


def stop_server():
    """Kill it without any warning, like a crash."""
    if server and server.poll() is None:
        server.kill()
        server.wait()


def server_log():
    with open(os.path.join(TMP, "server.log"), encoding="utf-8", errors="replace") as f:
        return f.read()


def run_create_admin(username, password=PASSWORD):
    with mock.patch("builtins.input", return_value=username), \
         mock.patch("getpass.getpass", return_value=password) as hidden, mock.patch("builtins.print"):
        create_admin.main()
    assert hidden.call_count == 2


def until(check, seconds=30):
    """Wait until check() is true."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.2)
    return False


class ServerCase(unittest.TestCase):
    maxDiff = 3000

    def assert_files_match(self):
        """The bucket has exactly the PDFs that belong to a file of a user."""
        def same():
            return bucket_files() == {r[0] for r in sql("SELECT stored FROM files WHERE stored IS NOT NULL")}
        self.assertTrue(until(same), "Files in the bucket do not match the database")
        self.assertTrue(until(lambda: not sql("SELECT * FROM pdf_cleanup"), 5))
        self.assertEqual(sql("SELECT COUNT(*) FROM chunks JOIN files ON files.id = file_id WHERE state = 'error'"), [(0,)])

    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(shutil.rmtree, TMP, ignore_errors=True)
        cls.addClassCleanup(clean_up)
        start_server()


def clean_up():
    stop_server()
    database.pool().close()
    delete_run(database.DB_SCHEMA, storage.BUCKET)


def delete_run(schema, bucket):
    assert schema.startswith("test_") and bucket.startswith("test-")
    sql(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
    if storage._call("GET", f"/bucket/{bucket}", ok=(200, 400, 404)).status_code != 200:
        return
    if names := list(bucket_files(bucket)):
        storage._call("DELETE", f"/object/{bucket}", json={"prefixes": names})
    storage._call("DELETE", f"/bucket/{bucket}")
