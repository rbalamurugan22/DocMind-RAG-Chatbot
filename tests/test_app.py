"""End-to-end tests against a real server process, a temporary database and a
fake LLM. Your own accounts and documents are not touched.

    .\\venv\\Scripts\\python.exe tests\\test_app.py

The tests build on each other and run in the order of their numbers.
"""

import glob
import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from unittest import mock

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="docmind-test-")
DB, CHROMA, PDFS, LOG = (os.path.join(TMP, n) for n in ("test.db", "chroma", "pdfs", "log.jsonl"))
LEGACY_DOCS = [("h1", "legacy.pdf", 2, 2), ("h2", "halfsaved.pdf", 3, 1)]  # hash, name, chunks, saved
LEGACY_SCRIPT = """
import sys, json, chromadb
col = chromadb.PersistentClient(sys.argv[1]).get_or_create_collection("knowledge_base", embedding_function=None)
for file_hash, name, total, saved in json.loads(sys.argv[2]):
    for n in range(saved):
        col.upsert(
            ids=[f"{file_hash}-{n}"], embeddings=[[1.0 / 384 ** 0.5] * 384],
            documents=[f"Legacy code LEGACY-{n}77 text"],
            metadatas=[{"source": name, "page": n + 1, "file_hash": file_hash,
                        "chunk_total": total, "indexed_at": 1.0}])
"""
os.environ.update(
    DB_PATH=DB, CHROMA_DIR=CHROMA, PDF_DIR=PDFS, TEST_LOG=LOG, SECRET_KEY="test-only", HOST="127.0.0.1",
    USER_DAILY_QUESTIONS="80", APP_DAILY_QUESTIONS="450", MAX_PDFS_PER_USER="20", MAX_UPLOAD_MB="40",
    MAX_STORAGE_MB_PER_USER="3",
    PYTHONIOENCODING="utf-8",
)
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    os.environ["PORT"] = str(s.getsockname()[1])
URL = f"http://127.0.0.1:{os.environ['PORT']}"
sys.path.insert(0, ROOT)

import accounts  # noqa: E402
import chats  # noqa: E402
import create_admin  # noqa: E402
import keyword_index  # noqa: E402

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


def sql(query, *args):
    con = sqlite3.connect(DB, timeout=15)
    try:
        with con:
            return con.execute(query, args).fetchall()
    finally:
        con.close()


def file_hash(data):
    return hashlib.sha256(data).hexdigest()


def saved_files():
    """Files on disk, which must be exactly the ones that belong to a user."""
    return {os.path.relpath(p, PDFS).replace("\\", "/")
            for p in glob.glob(os.path.join(PDFS, "**", "*"), recursive=True) if os.path.isfile(p)}


def user_id(username):
    return sql("SELECT id FROM users WHERE username = ?", username)[0][0]


def log_events(kind):
    if not os.path.exists(LOG):
        return []
    with open(LOG, encoding="utf-8") as f:
        return [e for e in map(json.loads, f) if e["event"] == kind]


class Client:
    def __init__(self):
        self.http = requests.Session()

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


def start_server():
    global server
    with open(os.path.join(TMP, "server.log"), "a") as out:
        server = subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "tests", "fake_server.py")],
            stdout=out, stderr=out, cwd=TMP)
    for _ in range(600):
        if server.poll() is not None:
            raise AssertionError("Server stopped:\n" + server_log())
        try:
            requests.get(URL + "/login", timeout=2)
            return
        except requests.RequestException:
            time.sleep(0.5)
    raise AssertionError("Server did not start:\n" + server_log())


def stop_server():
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


admin, alice, bob = Client(), Client(), Client()
anna, ben = Client(), Client()  # for the saved chats
ANNA_PDF = make_pdf("Intro page", "The delta code is DELTA-5 for Anna")
BEN_PDF = make_pdf("The kappa code is KAPPA-9 for Ben")


def database_bytes():
    data = b""
    for path in glob.glob(DB + "*"):
        with open(path, "rb") as f:
            data += f.read()
    return data


class Tests(unittest.TestCase):
    def assert_files_match(self):
        self.assertEqual(saved_files(), {r[0] for r in sql("SELECT stored FROM pdfs")})
        self.assertEqual(sql("SELECT * FROM pdf_cleanup"), [])

    @classmethod
    def setUpClass(cls):
        # Documents as the single-user version stored them. Made in a separate
        # process, because Windows keeps open ChromaDB files locked.
        subprocess.run([sys.executable, "-c", LEGACY_SCRIPT, CHROMA, json.dumps(LEGACY_DOCS)], check=True)
        start_server()

    @classmethod
    def tearDownClass(cls):
        stop_server()
        cls.addClassCleanup(shutil.rmtree, TMP, ignore_errors=True)

    # ---- accounts ----
    def test_01_signup_and_approval(self):
        c = Client()
        for bad in ({"password": "short", "confirm": "short"}, {"confirm": "different1"},
                    {"username": "a b"}, {"name": " "}):
            self.assertEqual(c.signup("alice", **bad).status_code, 400, bad)
        # Asking for another role or status must not work.
        self.assertEqual(c.signup("alice", role="admin", status="approved", admin="1").status_code, 302)
        self.assertEqual(sql("SELECT role, status FROM users"), [("user", "pending")])
        self.assertEqual(c.signup("ALICE").status_code, 409)
        for name in ("bob", "carol", "dave"):
            c.signup(name)

        self.assertEqual(c.login("alice").status_code, 403)
        run_create_admin("boss")
        self.assertEqual(admin.login("boss").status_code, 302)
        for name in ("alice", "bob", "dave"):
            admin.admin("approve", name)
        admin.admin("reject", "carol")
        self.assertIn("rejected", c.login("carol").text)
        self.assertEqual(alice.login("alice").status_code, 302)
        self.assertEqual(bob.login("bob").status_code, 302)

    def test_02_create_admin_errors(self):
        for name, password in (("boss", PASSWORD), ("newboss", "short")):
            with self.assertRaises(SystemExit):
                run_create_admin(name, password)

    def test_03_password_is_hashed(self):
        for (value,) in sql("SELECT password_hash FROM users"):
            self.assertTrue(value.startswith("scrypt:"))
        with open(DB, "rb") as f:
            self.assertNotIn(PASSWORD.encode(), f.read())

    def test_04_block_ends_session(self):
        dave = Client()
        dave.login("dave")
        self.assertEqual(dave.api("GET", "/documents").status_code, 200)
        admin.admin("block", "dave")
        self.assertEqual(dave.api("GET", "/documents").status_code, 401)
        self.assertIn("blocked", dave.login("dave").text)
        admin.admin("unblock", "dave")
        self.assertEqual(dave.login("dave").status_code, 302)

    def test_05_login_is_required_everywhere(self):
        c = Client()
        c.csrf = c.token()
        for method, path in (("GET", "/documents"), ("POST", "/upload"), ("POST", "/chat"), ("POST", "/reset"),
                             ("GET", "/pdf/x")):
            self.assertEqual(c.api(method, path).status_code, 401, path)
        for method, path in (("GET", "/"), ("GET", "/admin"), ("GET", "/change-password"), ("POST", "/logout"),
                             ("POST", f"/admin/users/{user_id('bob')}/delete")):
            r = c.api(method, path)
            self.assertEqual((r.status_code, r.headers.get("Location")), (302, "/login"), path)

    def test_06_normal_user_cannot_use_admin(self):
        self.assertEqual(alice.api("GET", "/admin").status_code, 403)
        before = sql("SELECT * FROM users ORDER BY id")
        for action in ("approve", "reject", "block", "unblock", "delete", "reset-password", "limit"):
            r = alice.api("POST", f"/admin/users/{user_id('bob')}/{action}",
                          data={"confirm": "yes", "limit": "9"})
            self.assertEqual(r.status_code, 403, action)
        self.assertEqual(sql("SELECT * FROM users ORDER BY id"), before)

    def test_07_csrf(self):
        for path in ("/upload", "/chat", "/reset", "/logout", "/change-password",
                     f"/admin/users/{user_id('bob')}/block"):
            for headers in ({}, {"X-CSRF-Token": "wrong"}, {"X-CSRF-Token": bob.csrf}):
                r = admin.http.post(URL + path, headers=headers, allow_redirects=False)
                self.assertEqual(r.status_code, 400, path)
        self.assertEqual(admin.api("GET", "/documents").status_code, 200)
        count = sql("SELECT COUNT(*) FROM users")
        c = Client()
        c.token()
        c.http.post(URL + "/signup", data={"name": "x", "username": "xxxx", "password": PASSWORD, "confirm": PASSWORD})
        r = c.http.post(URL + "/login", data={"username": "alice", "password": PASSWORD}, allow_redirects=False)
        self.assertEqual(r.headers["Location"], "/login")
        self.assertEqual(sql("SELECT COUNT(*) FROM users"), count)
        self.assertEqual(c.http.get(URL + "/documents").status_code, 401)

    def test_08_cookie_flags_and_session_expiry(self):
        c = Client()
        cookie = c.login("dave").headers["Set-Cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Lax", cookie)
        self.assertEqual(c.api("GET", "/documents").status_code, 200)
        sql("UPDATE sessions SET expires_at = 1 WHERE user_id = ?", user_id("dave"))
        self.assertEqual(c.api("GET", "/documents").status_code, 401)

    def test_09_logout(self):
        c = Client()
        c.login("dave")
        old = c.http.cookies.copy()
        self.assertEqual(c.form("/logout", "/").status_code, 302)
        self.assertEqual(c.api("GET", "/documents").status_code, 401)
        c.http.cookies = old  # a copied cookie must not work either
        self.assertEqual(c.api("GET", "/documents").status_code, 401)

    def test_10_lockout(self):
        c = Client()
        codes = [c.login("dave", "wrong password").status_code for _ in range(5)]
        self.assertEqual(codes, [401] * 4 + [429])
        self.assertEqual(c.login("dave").status_code, 429)  # even with the right password
        left = sql("SELECT locked_until FROM login_failures WHERE username = 'dave'")[0][0] - time.time()
        self.assertTrue(880 < left <= 900, left)
        self.assertEqual(Client().login("alice").status_code, 302)  # others are not affected
        sql("UPDATE login_failures SET locked_until = ? WHERE username = 'dave'", time.time() - 1)
        self.assertEqual(c.login("dave", "wrong password").status_code, 401)  # counting starts again
        self.assertEqual(c.login("dave").status_code, 302)
        # Many guesses at the same time do not get more than 5 checks.
        clients = [Client() for _ in range(15)]
        with ThreadPoolExecutor(15) as pool:
            codes = list(pool.map(lambda x: x.login("nobody", "wrong password").status_code, clients))
        self.assertEqual(codes.count(401), 4)

    def test_11_reset_and_forced_change(self):
        dave = Client()
        sql("DELETE FROM login_failures")
        self.assertEqual(dave.login("dave").status_code, 302)
        page = admin.admin("reset-password", "dave").text
        temp = re.search(r'temp-password">(\w+)<', page).group(1)
        self.assertNotIn(temp, admin.http.get(URL + "/admin").text)  # shown once
        self.assertEqual(dave.api("GET", "/documents").status_code, 401)
        self.assertEqual(dave.login("dave").status_code, 401)  # old password
        self.assertEqual(dave.form("/login", username="dave", password=temp).status_code, 302)
        dave.csrf = dave.token("/change-password")
        self.assertEqual(dave.api("GET", "/").headers["Location"], "/change-password")
        for method, path in (("GET", "/documents"), ("POST", "/chat"), ("POST", "/upload"), ("POST", "/reset")):
            self.assertEqual(dave.api(method, path).status_code, 403)
        change = lambda **d: dave.form("/change-password", "/change-password", **d).status_code
        self.assertEqual(change(current="nope", password=PASSWORD, confirm=PASSWORD), 400)
        self.assertEqual(change(current=temp, password=temp, confirm=temp), 400)
        self.assertEqual(change(current=temp, password=PASSWORD, confirm=PASSWORD), 302)
        self.assertEqual(dave.http.get(URL + "/documents").status_code, 200)
        self.assertEqual(Client().login("dave", temp).status_code, 401)
        self.assertEqual(Client().login("dave").status_code, 302)
        self.assertNotIn(temp, server_log())

    def test_12_last_admin(self):
        for action in ("block", "delete"):
            self.assertIn("/admin", admin.admin(action, "boss", confirm="yes").headers["Location"])
            self.assertIn("last admin", admin.http.get(URL + "/admin").text)
        self.assertEqual(sql("SELECT status FROM users WHERE username = 'boss'"), [("approved",)])
        # Two admins deleting each other at the same time: one must remain.
        run_create_admin("boss2")
        other = Client()
        other.login("boss2")
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(admin.admin, "block", "boss2"), pool.submit(other.admin, "block", "boss")]
            for j in jobs:
                try:
                    j.result()
                except AttributeError:
                    pass  # blocked before the page with the token was loaded
        left = sql("SELECT COUNT(*) FROM users WHERE role = 'admin' AND status = 'approved'")[0][0]
        self.assertEqual(left, 1)
        sql("UPDATE users SET status = 'approved' WHERE username = 'boss'")
        admin.login("boss")
        admin.admin("delete", "boss2", confirm="yes")
        self.assertEqual(sql("SELECT COUNT(*) FROM users WHERE username = 'boss2'"), [(0,)])

    # ---- documents ----
    def test_20_legacy_documents_go_to_first_admin(self):
        self.assertEqual(admin.docs()["documents"], ["legacy.pdf"])  # the half-saved file is dropped
        r = admin.ask("What is LEGACY-177?").json()
        self.assertEqual([(s["filename"], s["page"]) for s in r["sources"]], [("legacy.pdf", 2)])
        self.assertEqual(alice.docs()["documents"], [])
        # There is no saved PDF for it.
        r = admin.api("GET", f"/pdf/{r['sources'][0]['file']}")
        self.assertEqual((r.status_code, r.json()["error"]), (404, "Upload this PDF again to view the page."))

    def test_21_upload_answer_page(self):
        self.assertIn("No documents", alice.ask("anything?").json()["answer"])
        self.assertEqual(alice.used(), 0)  # no LLM call, not counted
        alice.upload(notes=make_pdf("Intro page", "", "The alpha code is ALPHA-42 for Alice"))
        job = alice.wait()["jobs"][0]
        self.assertEqual((job["state"], job["status"], job["pages_without_text"]), ("ready", "added", 1))
        r = alice.ask("What is ALPHA-42?").json()
        self.assertIn("ALPHA-42", r["answer"])
        self.assertEqual([(s["filename"], s["page"]) for s in r["sources"]], [("notes.pdf", 3)])
        self.assertEqual(r["usage"], {"used": 1, "limit": 80})
        self.assertIn("Daily usage: 1 / 80", alice.http.get(URL + "/").text)
        r = alice.ask("What is GAMMA-1?").json()
        self.assertEqual((r["answer"], r["sources"]), (NOT_FOUND, []))
        self.assertEqual(alice.used(), 2)

    def test_22_bad_files(self):
        r = alice.api("POST", "/upload", files=[
            ("files", ("empty.pdf", b"")), ("files", ("text.pdf", b"hello")),
            ("files", ("broken.pdf", b"%PDF-1.4 broken")), ("files", ("scan.pdf", make_pdf("", ""))),
            ("files", ("good.pdf", make_pdf("Good text")))])
        self.assertEqual(r.status_code, 202)
        errors = {j["filename"]: j.get("error") for j in alice.wait()["jobs"]}
        for name, part in (("empty.pdf", "empty"), ("text.pdf", "not a PDF"), ("broken.pdf", "corrupt"),
                           ("scan.pdf", "scanned")):
            self.assertIn(part, errors[name])
        self.assertIsNone(errors["good.pdf"])
        self.assert_files_match()  # nothing is left of the bad files
        self.assertEqual(alice.api("POST", "/upload").status_code, 400)
        self.assertEqual(alice.ask(" ").status_code, 400)
        self.assertEqual(alice.ask("x" * 2001).status_code, 400)

    def test_23_duplicate_and_replace_are_per_user(self):
        pdf = make_pdf("Intro page", "", "The alpha code is ALPHA-42 for Alice")
        alice.upload(copy=pdf)
        job = [j for j in alice.wait()["jobs"] if j["filename"] == "copy.pdf"][0]
        self.assertEqual((job["status"], job["indexed_as"]), ("duplicate", "notes.pdf"))
        bob.upload(notes=pdf)  # for Bob it is a new file
        self.assertEqual(bob.wait()["jobs"][0]["status"], "added")
        bob.upload(notes=make_pdf("The beta code is BETA-7 for Bob"))
        self.assertEqual([j for j in bob.wait()["jobs"]][-1]["status"], "replaced")
        self.assertEqual(bob.pdf(pdf).status_code, 404)  # the old version is gone
        self.assertEqual(alice.pdf(pdf).content, pdf)  # Alice still has hers
        self.assert_files_match()
        self.assertEqual(bob.ask("ALPHA-42?").json()["answer"], NOT_FOUND)
        self.assertNotIn("ALPHA", json.dumps(log_events("llm")[-1]["chunks"]))
        self.assertEqual(alice.ask("ALPHA-42?").json()["sources"][0]["page"], 3)

    def test_24_isolation(self):
        bob_id = user_id("bob")
        bob_collection = sql("SELECT collection FROM users WHERE id = ?", bob_id)[0][0]
        ids = {"user_id": bob_id, "id": bob_id, "user": "bob", "username": "bob", "collection": bob_collection}
        self.assertEqual(bob.ask("BETA-7?").json()["sources"][0]["filename"], "notes.pdf")
        r = alice.api("POST", "/chat", params=ids, json={"question": "What is BETA-7 for Bob?", **ids})
        self.assertEqual((r.json()["answer"], r.json()["sources"]), (NOT_FOUND, []))
        sent = json.dumps(log_events("llm")[-1]["chunks"])
        self.assertNotIn("BETA-7", sent)  # Bob's text did not reach the LLM either
        r = alice.api("GET", "/documents", params=ids).json()
        self.assertEqual(r["documents"], ["good.pdf", "notes.pdf"])
        self.assertNotIn(bob.docs()["jobs"][-1]["id"], json.dumps(r))
        # A forged session cookie is ignored.
        from flask import Flask
        from flask.sessions import SecureCookieSessionInterface
        fake = Flask("x")
        fake.secret_key = "guessed"
        value = SecureCookieSessionInterface().get_signing_serializer(fake).dumps({"sid": "x", "user_id": bob_id})
        r = requests.get(URL + "/documents", cookies={"docmind_session": value})
        self.assertEqual(r.status_code, 401)
        # Clear with changed IDs removes only Alice's own files.
        r = alice.api("POST", "/reset", params=ids, json=ids)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(alice.docs()["documents"], [])
        self.assertEqual(bob.docs()["documents"], ["notes.pdf"])
        self.assertEqual(admin.docs()["documents"], ["legacy.pdf"])
        self.assertEqual(bob.ask("BETA-7?").json()["sources"][0]["page"], 1)
        alice.upload(notes=make_pdf("The alpha code is ALPHA-42 for Alice"))
        alice.wait()

    def test_24b_pdf_is_private(self):
        data = make_pdf("The beta code is BETA-7 for Bob")
        source = bob.ask("BETA-7?").json()["sources"][0]
        self.assertEqual(source["file"], file_hash(data))
        r = bob.pdf(data)
        self.assertEqual((r.status_code, r.content), (200, data))
        self.assertEqual(r.headers["Content-Disposition"], "attachment")
        self.assertIn("sandbox", r.headers["Content-Security-Policy"])
        self.assertEqual(r.headers["Cache-Control"], "no-store")
        r = bob.api("GET", f"/pdf/{file_hash(data)}")
        part = bob.http.get(URL + f"/pdf/{file_hash(data)}", headers={"Range": "bytes=5-9"})
        self.assertEqual((part.status_code, part.content), (206, data[5:10]))

        bob_id = user_id("bob")
        stored = sql("SELECT stored FROM pdfs WHERE user_id = ? AND file_hash = ?", bob_id, file_hash(data))[0][0]
        self.assertNotIn("notes", stored)
        for other in (alice, admin):
            r = other.pdf(data, params={"user_id": bob_id, "user": "bob"})
            self.assertEqual(r.status_code, 404)
            self.assertNotIn("again", r.json()["error"])
            for path in (stored, stored.split("/")[1], "../" + stored, "..%2f" + stored.replace("/", "%2f"),
                         "..%5c..%5ctest.db", f"{bob_id}/{file_hash(data)}"):
                self.assertEqual(other.api("GET", "/pdf/" + path).status_code, 404, path)
            self.assertEqual(other.api("GET", "/static/../pdfs/" + stored).status_code, 404)
        self.assertEqual(requests.get(URL + f"/pdf/{file_hash(data)}").status_code, 401)

    def test_24c_old_document_without_pdf(self):
        data = make_pdf("The alpha code is ALPHA-42 for Alice")
        stored = sql("SELECT stored FROM pdfs WHERE user_id = ? AND file_hash = ?", user_id("alice"), file_hash(data))
        os.remove(os.path.join(PDFS, stored[0][0]))
        sql("DELETE FROM pdfs WHERE user_id = ? AND file_hash = ?", user_id("alice"), file_hash(data))
        self.assertIn("Upload this PDF again", alice.pdf(data).json()["error"])
        for saved in (True, False):  # the second upload has nothing left to do
            alice.upload(other_name=data)
            job = alice.wait()["jobs"][-1]
            self.assertEqual((job["status"], job["pdf_saved"], job["chunks_added"]), ("duplicate", saved, 0))
        self.assertEqual(alice.pdf(data).content, data)
        self.assertEqual(alice.docs()["documents"], ["notes.pdf"])
        alice.ask("ALPHA-42?")
        self.assertEqual(len(log_events("llm")[-1]["chunks"]), 1)  # not indexed twice
        self.assert_files_match()

    def test_24d_storage_limit(self):
        mb = 1024 * 1024
        alice.upload(big1=make_pdf("Big one", padding=2 * mb), big2=make_pdf("Big two", padding=2 * mb))
        jobs = {j["filename"]: j.get("error") for j in alice.wait()["jobs"]}
        self.assertIsNone(jobs["big1.pdf"])
        self.assertEqual(jobs["big2.pdf"], "Storage limit reached. You can keep up to 3 MB of PDFs.")
        alice.upload(big1=make_pdf("Big one, second version", padding=2 * mb + 9))  # replaces, so it fits
        self.assertEqual(alice.wait()["jobs"][-1]["status"], "replaced")
        self.assert_files_match()
        alice.api("POST", "/reset")
        self.assertEqual(sql("SELECT * FROM pdfs WHERE user_id = ?", user_id("alice")), [])
        self.assert_files_match()
        alice.upload(notes=make_pdf("The alpha code is ALPHA-42 for Alice"))
        alice.wait()

    def test_24e_keyword_index(self):
        def index(*texts):
            k = keyword_index.KeywordIndex()
            for n, text in enumerate(texts):
                k.add([str(n)], [text], [{"file_hash": f"h{n}", "source": "s.pdf", "page": n + 1}])
            return k
        k = index("Subject CS3451 by Dr. Raman", "Subject CS-3452", "Subject phone 044-2235-8890",
                  "Subject \u0ba4\u0bae\u0bbf\u0bb4\u0bcd", "Subject five", "Subject six")
        first = lambda q: [c["page"] for c in k.search(q, 5)]
        self.assertIn(1, first("Who teaches CS 3451?"))
        self.assertEqual(first("cs3452"), [2])
        self.assertEqual(first("whose number is 044-2235-8890"), [3])
        self.assertEqual(first("\u0ba4\u0bae\u0bbf\u0bb4\u0bcd"), [4])
        self.assertEqual(first("raman subject"), [1])  # the common word is ignored
        for odd in ("", "?!", '" OR text:*', "NEAR(a b)", "subject", "___", "a-b/c", "-", "'"):
            first(odd)  # must not fail
        k.delete_file("h0")
        self.assertEqual(first("CS3451"), [])
        self.assertEqual(index("other").search("CS3452", 5), [])  # every user has a separate index
        a, b, c = ({"chunk_id": i} for i in "abc")
        self.assertEqual(keyword_index.fuse([[a, b], [c, b]], 2), [b, a])

    def test_25_admin_page_has_no_private_data(self):
        page = admin.http.get(URL + "/admin").text
        self.assertIn("1/20", page)
        for private in ("notes.pdf", "ALPHA", "BETA", "legacy.pdf"):
            self.assertNotIn(private, page)

    def test_26_fair_queue(self):
        seen = len(log_events("ingest"))
        alice.upload(**{f"slow_a{i}": make_pdf(f"Alice file {i}") for i in range(1, 5)})
        time.sleep(0.3)  # a1 is being indexed now
        bob.upload(**{f"slow_b{i}": make_pdf(f"Bob file {i}") for i in range(1, 3)})
        def positions(client):
            return {j["filename"][5:7]: j["position"] for j in client.docs()["jobs"] if j["state"] == "queued" and j["position"]}
        self.assertEqual(positions(bob), {"b1": 1, "b2": 3})
        self.assertEqual(positions(alice), {"a2": 2, "a3": 4, "a4": 5})
        # Both can ask while files are being indexed.
        with ThreadPoolExecutor(2) as pool:
            a, b = pool.map(lambda c: c[0].ask(c[1]).json(), ((alice, "ALPHA-42?"), (bob, "BETA-7?")))
        self.assertIn("ALPHA-42", a["answer"])
        self.assertIn("BETA-7", b["answer"])
        self.assertTrue(positions(alice), "indexing should still be running")
        alice.wait(), bob.wait()
        order = [e["filename"][5:7] for e in log_events("ingest")[seen:]]
        self.assertEqual(order, ["a1", "b1", "a2", "b2", "a3", "a4"])

    def test_27_clear_while_indexing(self):
        alice.upload(slow_x=make_pdf("x"), slow_y=make_pdf("y"))
        time.sleep(0.3)
        bob.upload(slow_z=make_pdf("Bob again"))
        alice.api("POST", "/reset")
        bob.wait()
        time.sleep(1.5)
        self.assertEqual(alice.docs()["documents"], [])
        self.assertIn("slow_z.pdf", bob.docs()["documents"])
        self.assert_files_match()

    def test_28_pdf_and_upload_limits(self):
        alice.upload(**{f"f{i}": make_pdf(f"File number {i}") for i in range(22)})
        data = alice.wait()
        self.assertEqual(len(data["documents"]), 20)
        self.assertEqual(sum("limit" in j.get("error", "") for j in data["jobs"]), 2)
        alice.upload(f1=make_pdf("A new version of file 1"))  # replacing is allowed
        data = alice.wait()
        self.assertEqual((len(data["documents"]), data["jobs"][-1]["status"]), (20, "replaced"))
        self.assertEqual(len(bob.docs()["documents"]), 4)
        r = alice.upload(big=b"%PDF-" + b"x" * (41 * 1024 * 1024))
        self.assertEqual(r.status_code, 413)
        self.assertIn("40 MB", r.json()["error"])

    # ---- saved chats ----
    def test_29a_chat_is_created_with_the_first_question(self):
        for client, name, pdf in ((anna, "anna", ANNA_PDF), (ben, "ben", BEN_PDF)):
            Client().signup(name)
            admin.admin("approve", name)
            client.login(name)
        self.assertEqual(anna.chats(), {"chats": [], "next": None})
        # Refused questions leave no empty chat behind.
        for bad in ("", "  ", "x" * 5000):
            self.assertEqual(anna.ask(bad).status_code, 400)
        self.assertEqual(anna.chats()["chats"], [])
        # An answer without documents is saved, but not counted.
        r = anna.ask("Is  anything\nhere?").json()
        self.assertIn("No documents", r["answer"])
        self.assertEqual((r["chat"]["title"], anna.used()), ("Is anything here?", 0))
        self.assertEqual(anna.chat(r["chat"]["id"])["messages"][0]["answer"], r["answer"])
        for client, pdf in ((anna, ANNA_PDF), (ben, BEN_PDF)):
            client.upload(own=pdf)
            client.wait()

        calls, start = len(log_events("llm")), time.time()
        question = "What is the code DELTA-5 and who is allowed to use it in the building at night?"
        r = anna.ask(question)
        self.assertEqual(r.events[0]["chat"], r.json()["chat"])
        chat = r.json()["chat"]
        self.assertEqual(chat["title"], "What is the code DELTA-5 and who is allowed to use it in…")
        self.assertEqual(len(log_events("llm")) - calls, 1)  # no extra call for the title
        self.assertEqual(anna.chats()["chats"][0], chat)
        message, = anna.chat(chat["id"])["messages"]
        self.assertEqual((message["question"], message["answer"]), (question, r.json()["answer"]))
        self.assertTrue(start - 1 <= message["time"] <= time.time() + 1)
        source, = message["sources"]
        self.assertEqual((source["filename"], source["page"], source["file"], source["removed"]),
                         ("own.pdf", 2, file_hash(ANNA_PDF), False))
        self.assertIn("DELTA-5", source["snippet"])
        # The next question goes into the same chat, which moves to the top.
        first = anna.chats()["chats"][1]["id"]
        r = anna.ask("DELTA-5 again", chat_id=first).json()
        self.assertEqual((r["chat"]["id"], r["chat"]["title"]), (first, "Is anything here?"))
        self.assertEqual([c["id"] for c in anna.chats()["chats"]], [first, chat["id"]])
        self.assertEqual([m["question"] for m in anna.chat(first)["messages"]], ["Is  anything\nhere?", "DELTA-5 again"])

    def test_29b_chats_are_private(self):
        secret = ben.ask("KAPPA-9 secret question").json()["chat"]["id"]
        before, used, calls = ben.chat(secret), anna.used(), len(log_events("llm"))
        ben_id = user_id("ben")
        ids = {"user_id": ben_id, "id": ben_id, "user": "ben"}
        for other in (anna, admin):
            answers = [
                other.api("GET", f"/chats/{secret}", params=ids),
                other.api("GET", f"/chats/{secret}?before=999999"),
                other.api("POST", f"/chats/{secret}/rename", params=ids, json={"title": "stolen", **ids}),
                other.api("POST", f"/chats/{secret}/delete", params=ids, json=ids),
                other.ask("DELTA-5", chat_id=secret, **ids),
            ]
            unknown = other.api("GET", "/chats/" + "0" * 32)
            for r in answers:  # exactly the same reply as for a chat that does not exist
                self.assertEqual((r.status_code, r.text), (404, unknown.text))
            self.assertNotIn("KAPPA", json.dumps(other.api("GET", "/chats", params=ids).json()))
            cursor = f"{time.time() + 99}_{secret}"
            self.assertNotIn(secret, json.dumps(other.chats(before=cursor)))
        self.assertEqual((anna.used(), len(log_events("llm"))), (used, calls))  # refused before any LLM call
        admin.api("POST", "/chats/delete-all", params=ids, json=ids)
        self.assertEqual(ben.chat(secret), before)
        # Without login or CSRF token.
        for method, path in (("GET", "/chats"), ("GET", f"/chats/{secret}"), ("POST", f"/chats/{secret}/rename"),
                             ("POST", f"/chats/{secret}/delete"), ("POST", "/chats/delete-all")):
            self.assertEqual(requests.request(method, URL + path, allow_redirects=False).status_code, 401)
            if method == "POST":
                self.assertEqual(ben.http.post(URL + path).status_code, 400)
        self.assertEqual(ben.chat(secret), before)
        # The admin page shows nothing of it.
        page = admin.http.get(URL + "/admin").text
        for private in ("KAPPA", "secret question", "DELTA", "Is anything here", secret):
            self.assertNotIn(private, page)

    def test_29c_odd_input(self):
        text = "<img src=x onerror=alert(1)> '; DROP TABLE chats; -- \u0b85\u0bae\u0bcd\u0bae\u0bbe DELTA-5"
        chat = anna.ask(text).json()["chat"]["id"]
        self.assertEqual(anna.chat(chat)["messages"][0]["question"], text)  # stored as it is, escaped when shown
        r = anna.api("POST", "/chat", data='{"question": "half emoji \\ud83d DELTA-5"}'.encode())
        self.assertEqual(r.status_code, 400)  # not sent as JSON
        self.assertEqual(anna.ask("half emoji \ud83d DELTA-5").status_code, 200)
        for bad in ("x", "\ud83d", 5, ["a"], {"a": 1}, ""):
            self.assertEqual(anna.ask("DELTA-5", chat_id=bad).status_code, 404, bad)
        for before, code in (("x", 400), ("1_2_3", 400), ("nan_x", 200), ("a_b", 400)):
            self.assertEqual(anna.api("GET", "/chats", params={"before": before}).status_code, code)
        for before in ("x", "-1", "9" * 40, "-" + "9" * 40):
            self.assertEqual(anna.api("GET", f"/chats/{chat}", params={"before": before}).status_code, 200)

    def test_29d_rename_and_delete(self):
        chat = anna.ask("DELTA-5 to rename").json()["chat"]["id"]
        order = [c["id"] for c in anna.chats()["chats"]]
        r = anna.api("POST", f"/chats/{chat}/rename", json={"title": "  <b>My</b>  title "})
        self.assertEqual(r.json()["chat"]["title"], "<b>My</b> title")
        self.assertEqual([c["id"] for c in anna.chats()["chats"]], order)
        for bad in ("", "  ", "x" * 81, None, 5):
            self.assertEqual(anna.api("POST", f"/chats/{chat}/rename", json={"title": bad}).status_code, 400)
        self.assertEqual(anna.chat(chat)["chat"]["title"], "<b>My</b> title")

        used, docs, ben_chats = anna.used(), anna.docs()["documents"], ben.chats()
        self.assertEqual(anna.api("POST", f"/chats/{chat}/delete").status_code, 200)
        self.assertEqual(anna.api("GET", f"/chats/{chat}").status_code, 404)
        self.assertNotIn(chat, json.dumps(anna.chats()))
        self.assertNotIn(b"DELTA-5 to rename", database_bytes())
        self.assertGreater(len(anna.chats()["chats"]), 1)
        self.assertEqual(anna.api("POST", "/chats/delete-all").status_code, 200)
        self.assertEqual(anna.chats(), {"chats": [], "next": None})
        self.assertEqual((anna.used(), anna.docs()["documents"], anna.pdf(ANNA_PDF).content), (used, docs, ANNA_PDF))
        self.assertEqual(ben.chats(), ben_chats)
        for table in ("messages", "sources"):  # nothing is left without a chat
            parent = {"messages": "chats", "sources": "messages"}[table]
            self.assertEqual(sql(f"SELECT COUNT(*) FROM {table} WHERE {parent[:-1]}_id NOT IN (SELECT id FROM {parent})"),
                             [(0,)])

    def test_29e_long_lists_come_in_parts(self):
        anna_id = user_id("anna")
        for n in range(65):  # two chats always have the same time
            sql("INSERT INTO chats VALUES (?, ?, ?, ?)", f"many{n:02}", anna_id, f"Chat {n}", 1000.1 + n // 2)
        for n in range(45):
            sql("INSERT INTO messages (chat_id, question, answer, status, created_at) VALUES ('many00', ?, 'a', 'done', 5)",
                f"Question {n}")
        seen, page = [], anna.chats()
        sizes = [len(page["chats"])]
        seen += page["chats"]
        while page["next"]:
            page = anna.chats(before=page["next"])
            sizes.append(len(page["chats"]))
            seen += page["chats"]
        self.assertEqual(sizes, [30, 30, 5])
        self.assertEqual([c["id"] for c in seen], [f"many{n:02}" for n in sorted(range(65), key=lambda n: (-(n // 2), -n))])
        page = anna.chat("many00")
        questions, sizes = [m["question"] for m in page["messages"]], [len(page["messages"])]
        while page["more"]:
            page = anna.chat("many00", before=page["messages"][0]["id"])
            questions = [m["question"] for m in page["messages"]] + questions
            sizes.append(len(page["messages"]))
        self.assertEqual((sizes, questions), ([20, 20, 5], [f"Question {n}" for n in range(45)]))
        anna.api("POST", "/chats/delete-all")

    def test_29f_user_leaves_while_the_answer_is_written(self):
        used = anna.used()
        first = anna.leave("SLOWSTREAM DELTA-5 one")
        self.assertTrue(anna.chat(first)["messages"][0]["writing"])
        second = anna.ask("DELTA-5 two").json()["chat"]["id"]  # another chat meanwhile
        time.sleep(1.2)
        partial = anna.chat(first)["messages"][0]
        if partial["writing"]:
            self.assertTrue("The delta code is DELTA-5 for Anna".startswith(partial["answer"]))
        message, = anna.finished(first)
        self.assertEqual((message["question"], message["answer"], message["error"]),
                         ("SLOWSTREAM DELTA-5 one", "The delta code is DELTA-5 for Anna", None))
        self.assertEqual(message["sources"][0]["page"], 2)
        self.assertEqual([m["question"] for m in anna.chat(second)["messages"]], ["DELTA-5 two"])
        self.assertEqual(anna.used(), used + 2)
        # Many answers at the same time stay in their own chats.
        with ThreadPoolExecutor(6) as pool:
            jobs = [(client, f"SLOWSTREAM {code} number {n}", code, pool.submit(client.ask, f"SLOWSTREAM {code} number {n}"))
                    for n in range(3) for client, code in ((anna, "DELTA-5"), (ben, "KAPPA-9"))]
        for client, question, code, job in jobs:
            message, = client.chat(job.result().json()["chat"]["id"])["messages"]
            self.assertEqual(message["question"], question)
            self.assertIn(code, message["answer"])

    def test_29g_failed_answers(self):
        used = anna.used()
        r = anna.ask("MIDFAIL DELTA-5").json()
        message, = anna.chat(r["chat"]["id"])["messages"]
        self.assertEqual(message["error"], r["error"])
        self.assertTrue(message["answer"] and "The delta code is DELTA-5 for Anna".startswith(message["answer"]))
        self.assertEqual((message["sources"], message["writing"]), ([], False))
        r = anna.ask("FAILLLM", chat_id=r["chat"]["id"])
        self.assertEqual(r.status_code, 502)
        message = anna.chat(r.json()["chat"]["id"])["messages"][1]
        self.assertEqual((message["answer"], message["error"]), ("", r.json()["error"]))
        chat = anna.leave("MIDFAIL SLOWSTREAM DELTA-5")  # fails after the user left
        self.assertTrue(anna.finished(chat)[0]["error"])
        self.assertEqual(anna.used(), used)
        # A question over the limit is not saved.
        count = len(anna.chats()["chats"])
        sql("UPDATE users SET daily_limit = ? WHERE id = ?", used, user_id("anna"))
        self.assertEqual(anna.ask("DELTA-5 over the limit").status_code, 429)
        sql("UPDATE users SET daily_limit = NULL WHERE id = ?", user_id("anna"))
        self.assertEqual(len(anna.chats()["chats"]), count)

    def test_29h_chat_deleted_while_the_answer_is_written(self):
        used = anna.used()
        chat = anna.leave("SLOWSTREAM DELTA-5 deleted")
        self.assertEqual(anna.api("POST", f"/chats/{chat}/delete").status_code, 200)
        time.sleep(3)
        self.assertEqual(anna.api("GET", f"/chats/{chat}").status_code, 404)
        self.assertNotIn(chat, json.dumps(anna.chats()))
        self.assertEqual(anna.used(), used + 1)

    def test_29i_logout_and_restart(self):
        old = anna.ask("DELTA-5 before the restart").json()["chat"]["id"]
        before = anna.chat(old), anna.chats()
        anna.form("/logout", "/")
        self.assertEqual(anna.api("GET", f"/chats/{old}").status_code, 401)
        anna.login("anna")
        self.assertEqual((anna.chat(old), anna.chats()), before)
        # The app stops while an answer is being written.
        cut = anna.leave("VERYSLOW DELTA-5 cut")
        time.sleep(2.5)
        stop_server()
        start_server()
        self.assertEqual(anna.chat(old)["messages"], before[0]["messages"])
        message, = anna.chat(cut)["messages"]
        self.assertEqual((message["writing"], message["error"]), (False, chats.INTERRUPTED))
        self.assertTrue("The delta code is DELTA-5 for Anna".startswith(message["answer"]))
        self.assertEqual(anna.chats()["chats"][0]["id"], cut)  # the latest chat

    def test_29j_removed_pdf(self):
        old = anna.ask("DELTA-5 source").json()["chat"]["id"]
        ben_chat = ben.ask("KAPPA-9 source").json()["chat"]["id"]
        answer = anna.chat(old)["messages"][0]["answer"]

        def check(removed, snippet):
            message = anna.chat(old)["messages"][0]
            source = message["sources"][0]
            self.assertEqual((message["answer"], source["filename"], source["page"]), (answer, "own.pdf", 2))
            self.assertEqual((source["removed"], bool(source["snippet"])), (removed, snippet))

        check(False, True)
        self.assertEqual(anna.docs()["files"], [file_hash(ANNA_PDF)])
        # Replaced while an answer from the old version is being written.
        running = anna.leave("SLOWSTREAM DELTA-5 running")
        anna.upload(own=make_pdf("The new code is SIGMA-6 for Anna"))
        self.assertEqual(anna.wait()["jobs"][-1]["status"], "replaced")
        check(True, False)
        source = anna.finished(running)[0]["sources"][0]
        self.assertEqual((source["removed"], source["snippet"]), (True, None))
        anna_id = user_id("anna")
        snippets = ("SELECT COUNT(*) FROM sources JOIN messages ON messages.id = message_id JOIN chats ON chats.id = chat_id"
                    " WHERE snippet IS NOT NULL AND user_id = ?")
        self.assertEqual(sql(snippets, anna_id), [(0,)])
        self.assertTrue(anna.pdf(ANNA_PDF).json()["removed"])
        # The same file again: the page opens again, the deleted text does not come back.
        anna.upload(other=ANNA_PDF)
        anna.wait()
        check(False, False)
        self.assertEqual(anna.pdf(ANNA_PDF).content, ANNA_PDF)
        # Clear removes documents and snippets, but no chats.
        anna.ask("SIGMA-6")
        self.assertEqual(sql(snippets, anna_id), [(1,)])
        count = len(anna.chats()["chats"])
        self.assertEqual(anna.api("POST", "/reset").status_code, 200)
        check(True, False)
        self.assertEqual((sql(snippets, anna_id), len(anna.chats()["chats"])), ([(0,)], count))
        source = ben.chat(ben_chat)["messages"][0]["sources"][0]
        self.assertEqual((source["removed"], "KAPPA-9" in source["snippet"]), (False, True))

    def test_29k_deleted_user(self):
        ben_id = user_id("ben")
        ben.leave("SLOWSTREAM KAPPA-9 last")
        self.assertIn(b"KAPPA-9", database_bytes())
        anna_chats = anna.chats()
        admin.admin("delete", "ben", confirm="yes")
        time.sleep(3)  # the unfinished answer must not come back
        self.assertEqual(sql("SELECT COUNT(*) FROM chats WHERE user_id = ?", ben_id), [(0,)])
        self.assertEqual(sql("SELECT COUNT(*) FROM messages WHERE question LIKE '%KAPPA%'"), [(0,)])
        self.assertNotIn(b"KAPPA-9", database_bytes())
        self.assertEqual(anna.chats(), anna_chats)

    def test_29l_old_database_is_backed_up_and_upgraded(self):
        folder = os.path.join(TMP, "old")
        os.mkdir(folder)
        path = os.path.join(folder, "docmind.db")
        tables = ("users", "user_usage", "pdfs", "sessions")
        with mock.patch.object(accounts, "DB_PATH", path), mock.patch("builtins.print"):
            accounts.init_db()
            self.assertFalse(os.path.exists(os.path.join(folder, "backups")))  # a new database needs none
            con = sqlite3.connect(path)
            for table in ("sources", "messages", "chats"):
                con.execute(f"DROP TABLE {table}")
            now = time.time()
            con.execute("ATTACH ? AS live", (DB,))
            for table in tables:
                con.execute(f"INSERT INTO {table} SELECT * FROM live.{table}")
            con.commit()
            before = [con.execute(f"SELECT * FROM {t}").fetchall() for t in tables]
            con.close()
            self.assertTrue(before[0])
            accounts.init_db()
            accounts.init_db()
            backup, = glob.glob(os.path.join(folder, "backups", "*.db"))  # only one
            self.assertGreater(os.path.getmtime(backup), now - 5)
            for file, count in ((path, 3), (backup, 0)):
                con = sqlite3.connect(file)
                self.assertEqual([con.execute(f"SELECT * FROM {t}").fetchall() for t in tables], before)
                self.assertEqual(con.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'"
                                             " AND name IN ('chats', 'messages', 'sources')").fetchone(), (count,))
                con.close()

    def test_29m_vector_cache_has_room_for_many_users(self):
        # ChromaDB splits its cache into 64 parts. With one place per part, the search
        # of one user failed as soon as another user's index landed in the same part.
        self.assertGreaterEqual(log_events("vector_cache")[-1]["size"] // 64, 6)

    # ---- question limits ----
    def test_30_failed_calls_are_not_counted(self):
        before = alice.used(), accounts.app_usage()["used"]
        for word, code, text in (("FAILLLM", 502, "error"), ("RATELIMIT", 429, "Wait a minute"),
                                 ("DAYQUOTA", 429, "daily quota"), ("BADJSON", 502, "unreadable")):
            calls = len(log_events("llm"))
            r = alice.ask(word)
            self.assertEqual(r.status_code, code)
            self.assertIn(text, r.json()["error"])
            # per-minute limit: 2 retries; daily quota: none; bad JSON: 1 retry
            self.assertEqual(len(log_events("llm")) - calls, {"RATELIMIT": 3, "BADJSON": 2}.get(word, 1))
        self.assertEqual((alice.used(), accounts.app_usage()["used"]), before)
        self.assertEqual(alice.ask("RATEONCE").status_code, 200)
        self.assertEqual(alice.used(), before[0] + 1)

    def test_30a_streaming(self):
        self.assertTrue(log_events("warm"))
        r = alice.ask("LABELS File-NUMBER NUMBER-3")  # no chunk has this code
        self.assertEqual((r.json()["answer"], hasattr(r, "events")), (NOT_FOUND, False))
        alice.upload(f3=make_pdf("The gamma code is GAMMA-3 here"))
        alice.wait()
        used = alice.used()
        r = alice.ask("LABELS GAMMA-3")
        *pieces, last = r.events
        answer = 'Say "hi" \\ \U0001f600 vitamin C\nnext. The gamma code is GAMMA-3 here'
        self.assertEqual(last["answer"], answer)
        self.assertEqual("".join(p["text"] for p in pieces), answer)
        self.assertGreater(len(pieces), 10)
        self.assertEqual(last["sources"][0]["filename"], "f3.pdf")
        self.assertEqual(last["usage"]["used"], used + 1)
        # Made-up IDs: no answer text at all.
        r = alice.ask("BADIDS GAMMA-3")
        self.assertEqual((r.json()["answer"], r.json()["sources"], hasattr(r, "events")), (NOT_FOUND, [], False))
        self.assertNotIn("Made-up", r.text)
        # A model that ignores the order still works, without early text.
        r = alice.ask("OTHERORDER GAMMA-3")
        self.assertEqual((len(r.events), r.json()["sources"][0]["page"]), (2, 1))

    def test_30c_failure_in_the_middle(self):
        used, calls = alice.used(), len(log_events("llm"))
        for word in ("MIDFAIL", "CUTOFF"):
            r = alice.ask(word + " GAMMA-3")
            self.assertIn("text", r.events[0])
            self.assertEqual(set(r.json()), {"error", "usage", "chat", "message"})
            self.assertEqual(r.json()["usage"]["used"], used)  # given back
        self.assertEqual(len(log_events("llm")) - calls, 2)  # no second try after text was shown
        # The user leaves in the middle: the question stays counted, once.
        with alice.api("POST", "/chat", json={"question": "SLOWSTREAM GAMMA-3"}, stream=True) as r:
            next(r.iter_lines())
        time.sleep(3)
        self.assertEqual(alice.used(), used + 1)
        self.assertEqual(alice.ask("GAMMA-3").status_code, 200)

    def test_30b_warning_colour_when_10_or_fewer_are_left(self):
        for used, warns in ((69, False), (70, True), (80, True)):
            sql("UPDATE user_usage SET count = ? WHERE user_id = ?", used, user_id("alice"))
            page = alice.http.get(URL + "/").text
            self.assertIn(f"Daily usage: {used} / 80", page)
            self.assertEqual("usage-low" in page, warns, used)

    def test_31_user_limit_with_many_requests(self):
        sql("UPDATE user_usage SET count = 75 WHERE user_id = ?", user_id("alice"))
        calls = len(log_events("llm"))
        with ThreadPoolExecutor(30) as pool:
            replies = list(pool.map(lambda _: alice.ask("SLOWLLM"), range(30)))
        self.assertEqual(sorted(r.status_code for r in replies), [200] * 5 + [429] * 25)
        self.assertEqual(len(log_events("llm")) - calls, 5)
        refused = [r for r in replies if r.status_code == 429][0].json()
        self.assertEqual((refused["error"], refused["usage"]), (USER_LIMIT, {"used": 80, "limit": 80}))
        self.assertEqual(alice.used(), 80)
        self.assertEqual(bob.ask("BETA-7?").status_code, 200)

    def test_32_admin_changes_limit(self):
        admin.admin("limit", "alice", limit="82")
        self.assertEqual([alice.ask("x").status_code for _ in range(3)], [200, 200, 429])
        for bad in ("-1", "abc", "9999999"):
            admin.admin("limit", "alice", limit=bad)
        self.assertEqual(alice.docs()["usage"], {"used": 82, "limit": 82})
        admin.admin("limit", "alice", limit="")
        self.assertEqual(alice.docs()["usage"]["limit"], 80)

    def test_33_app_limit_with_many_requests(self):
        sql("DELETE FROM user_usage")
        sql("UPDATE app_usage SET count = 445")
        clients = [alice, bob] * 12
        with ThreadPoolExecutor(24) as pool:
            replies = list(pool.map(lambda c: c.ask("SLOWLLM"), clients))
        self.assertEqual(sorted(r.status_code for r in replies), [200] * 5 + [429] * 19)
        self.assertEqual(accounts.app_usage()["used"], 450)
        self.assertEqual(alice.used() + bob.used(), 5)
        self.assertIn("The app has reached today's limit", [r for r in replies if r.status_code == 429][0].json()["error"])
        sql("UPDATE app_usage SET count = 10")

    def test_34_reset_times(self):
        utc = lambda *a: datetime(*a, tzinfo=timezone.utc)
        # Midnight in India is 18:30 UTC.
        self.assertEqual(accounts.user_day(utc(2026, 12, 26, 18, 29)), "2026-12-26")
        self.assertEqual(accounts.user_day(utc(2026, 12, 26, 18, 30)), "2026-12-27")
        # Midnight Pacific is 08:00 UTC in winter and 07:00 UTC in summer.
        self.assertEqual(accounts.app_day(utc(2026, 12, 26, 7, 59)), "2026-12-25")
        self.assertEqual(accounts.app_day(utc(2026, 12, 26, 8, 0)), "2026-12-26")
        self.assertEqual(accounts.app_day(utc(2026, 7, 1, 7, 0)), "2026-07-01")
        self.assertIn("after 1:30 PM India time.", accounts.app_limit_message(utc(2026, 12, 26, 5, 0)))
        self.assertIn("after 1:30 PM India time tomorrow.", accounts.app_limit_message(utc(2026, 12, 26, 10, 0)))
        sql("UPDATE user_usage SET day = '2000-01-01', count = 80")
        self.assertEqual(alice.used(), 0)

    # ---- delete and restart ----
    def test_40_delete_removes_only_that_user(self):
        bob.upload(slow_q1=make_pdf("Bob queued"), slow_q2=make_pdf("Bob queued 2"))
        bob_id = user_id("bob")
        collection = sql("SELECT collection FROM users WHERE id = ?", bob_id)[0][0]
        alice_docs = alice.docs()["documents"]
        folder = os.path.join(PDFS, collection)
        self.assertTrue(os.listdir(folder))
        admin.admin("delete", "bob")  # without confirmation nothing happens
        self.assertEqual(user_id("bob"), bob_id)
        admin.admin("delete", "bob", confirm="yes")
        self.assertEqual(bob.api("GET", "/documents").status_code, 401)
        self.assertEqual(Client().login("bob").status_code, 401)
        time.sleep(2.5)  # the file that was being indexed must not come back
        self.assertEqual(os.listdir(folder), [])
        self.assert_files_match()
        for table in ("sessions", "user_usage", "pdfs"):
            self.assertEqual(sql(f"SELECT COUNT(*) FROM {table} WHERE user_id = ?", bob_id), [(0,)])
        con = sqlite3.connect(os.path.join(CHROMA, "chroma.sqlite3"))
        self.assertEqual(con.execute("SELECT COUNT(*) FROM collections WHERE name = ?", (collection,)).fetchone(), (0,))
        con.close()
        with open(os.path.join(CHROMA, "chroma.sqlite3"), "rb") as f:
            data = f.read()
        self.assertNotIn(b"BETA-7", data)
        self.assertIn(b"File number 3", data)
        self.assertEqual(alice.docs()["documents"], alice_docs)
        self.assertEqual(admin.docs()["documents"], ["legacy.pdf"])
        # A new account with the same name starts empty.
        Client().signup("bob")
        admin.admin("approve", "bob")
        self.assertNotEqual(user_id("bob"), bob_id)
        new_bob = Client()
        new_bob.login("bob")
        self.assertEqual((new_bob.docs()["documents"], new_bob.used()), ([], 0))

    def test_41_restart(self):
        self.assertEqual(alice.ask("x").status_code, 200)
        before, used = alice.docs()["documents"], alice.used() + 1  # one more question below
        stop_server()
        # A file that a crash left half-written.
        sql("INSERT INTO pdf_cleanup VALUES ('crashed/x.pdf')")
        os.makedirs(os.path.join(PDFS, "crashed"))
        open(os.path.join(PDFS, "crashed", "x.pdf"), "w").close()
        start_server()
        self.assert_files_match()
        self.assertFalse(os.path.exists(os.path.join(PDFS, "crashed")))
        alice.ask("What is in file number 5?")
        self.assertIn("File number 5", json.dumps(log_events("llm")[-1]["chunks"]))
        data = make_pdf("File number 5")
        self.assertEqual(alice.pdf(data).content, data)
        self.assertEqual(alice.docs()["documents"], before)  # still logged in
        self.assertEqual(alice.used(), used)
        self.assertEqual(Client().login("dave").status_code, 302)
        self.assertEqual(admin.docs()["documents"], ["legacy.pdf"])
        r = admin.ask("LEGACY-177?").json()
        self.assertEqual(r["sources"][0]["page"], 2)
        # Vector folders of cleared and deleted knowledge bases are gone.
        self.assertEqual(sql("SELECT * FROM cleanup"), [])
        con = sqlite3.connect(os.path.join(CHROMA, "chroma.sqlite3"))
        known = {r[0] for r in con.execute("SELECT id FROM segments")}
        con.close()
        folders = {os.path.basename(p.rstrip("\\/")) for p in glob.glob(os.path.join(CHROMA, "*", ""))}
        self.assertEqual(folders - known, set())

    def test_42_second_copy_is_refused(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "fake_server.py")],
                           capture_output=True, text=True, timeout=300)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("already in use", r.stderr)

    def test_43_no_server_errors(self):
        self.assertNotIn("Traceback", server_log())


if __name__ == "__main__":
    unittest.main(verbosity=2)
