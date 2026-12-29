"""End-to-end tests, part 1: accounts, documents, limits, deleting and restarting.
See common.py for what they need. They build on each other and run in order.

    .\\venv\\Scripts\\python.exe tests\\test_app.py
"""

import json
import re
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

from common import (
    NOT_FOUND, PASSWORD, URL, USER_LIMIT, Client, ServerCase, file_hash, hold, in_database, log_events,
    make_pdf, run_create_admin, server_log, sql, start_server, stop_server, until, user_id)

import accounts
import keywords

admin, alice, bob = Client(), Client(), Client()


class Tests(ServerCase):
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
        self.assertEqual(in_database(PASSWORD), [])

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
    def test_20_privacy_notice(self):
        signup, main = Client().http.get(URL + "/signup").text, alice.http.get(URL + "/").text
        self.assertIn('id="upload-status"', main)  # really the main page, not the login page
        for text in ("Your account, PDFs and chats are stored in the cloud on Supabase.",
                     "Questions and matching PDF text are sent to Google Gemini.",
                     "Do not upload confidential files."):
            self.assertIn(text, signup)
            self.assertNotIn(text, main)
        self.assertIn("Up to 10 MB per upload and 200 pages per PDF.", main)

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
        ids = {"user_id": bob_id, "id": bob_id, "user": "bob", "username": "bob"}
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
        stored = sql("SELECT stored FROM files WHERE user_id = ? AND file_hash = ?", bob_id, file_hash(data))[0][0]
        self.assertNotIn("notes", stored)
        for other in (alice, admin):
            r = other.pdf(data, params={"user_id": bob_id, "user": "bob"})
            self.assertEqual(r.status_code, 404)
            for path in (stored, "../" + stored, "..%2f" + stored, "..%5c" + stored, f"{bob_id}/{file_hash(data)}"):
                self.assertEqual(other.api("GET", "/pdf/" + path).status_code, 404, path)
        self.assertEqual(requests.get(URL + f"/pdf/{file_hash(data)}").status_code, 401)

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
        self.assertEqual(sql("SELECT * FROM files WHERE user_id = ?", user_id("alice")), [])
        self.assert_files_match()
        alice.upload(notes=make_pdf("The alpha code is ALPHA-42 for Alice"))
        alice.wait()

    def test_24e_keyword_index(self):
        def add(username, *texts):
            """Save each text as one page of an indexed file."""
            owner, file_id = user_id(username), f"kw-{username}"
            sql("INSERT INTO files (id, user_id, file_hash, filename, size, state, active) VALUES (?, ?, ?, 's.pdf', 1, 'ready', TRUE)",
                file_id, owner, file_id)
            for n, text in enumerate(texts, start=1):
                words = keywords.words_of(text)
                sql("INSERT INTO chunks (user_id, file_id, page, text, words, keywords, embedding)"
                    " VALUES (?, ?, ?, ?, ?, ?::tsvector, ?::halfvec)",
                    owner, file_id, n, text, len(words), keywords.text_vector(words), str([0.1] * 384))
            return owner

        def first(q, owner=None):
            with accounts.db() as con:
                return [r["page"] for r in con.execute(keywords.SEARCH, {
                    "user_id": owner or carol, "terms": keywords.question_terms(q), "limit": 5})]
        carol = add("carol", "Subject CS3451 by Dr. Raman", "Subject CS-3452", "Subject phone 044-2235-8890",
                    "Subject \u0ba4\u0bae\u0bbf\u0bb4\u0bcd", "Subject five", "Subject six")
        dave = add("dave", "other")
        self.assertIn(1, first("Who teaches CS 3451?"))
        self.assertEqual(first("cs3452"), [2])
        self.assertEqual(first("whose number is 044-2235-8890"), [3])
        self.assertEqual(first("\u0ba4\u0bae\u0bbf\u0bb4\u0bcd"), [4])
        self.assertEqual(first("raman subject"), [1])  # the common word is ignored
        for odd in ("", "?!", '" OR text:*', "NEAR(a b)", "subject", "___", "a-b/c", "-", "'", "a' | 'b", "\\", "a:b & !c"):
            first(odd)  # must not fail
        self.assertEqual(first("CS3452", dave), [])  # only the user's own chunks
        sql("UPDATE files SET active = FALSE WHERE id = 'kw-carol'")
        self.assertEqual(first("CS3452"), [])  # a file that is not ready is not used
        sql("DELETE FROM files WHERE id LIKE 'kw-%'")
        a, b, c = ({"chunk_id": i} for i in "abc")
        self.assertEqual(keywords.fuse([[a, b], [c, b]], 2), [b, a])

    def test_25_admin_page_has_no_private_data(self):
        page = admin.http.get(URL + "/admin").text
        self.assertIn("1/10", page)
        for private in ("notes.pdf", "ALPHA", "BETA"):
            self.assertNotIn(private, page)

    def test_26_fair_queue(self):
        seen = len(log_events("ingest"))

        def positions(client):
            return {j["filename"][5:7]: j["position"] for j in client.docs()["jobs"] if j["position"]}
        with hold():
            alice.upload(**{f"slow_a{i}": make_pdf(f"Alice file {i}") for i in range(1, 5)})
            self.assertTrue(until(lambda: len(log_events("ingest")) > seen))  # a1 is being indexed now
            bob.upload(**{f"slow_b{i}": make_pdf(f"Bob file {i}") for i in range(1, 3)})
            self.assertEqual(positions(bob), {"b1": 1, "b2": 3})
            self.assertEqual(positions(alice), {"a2": 2, "a3": 4, "a4": 5})
            # Both can ask while files are being indexed.
            with ThreadPoolExecutor(2) as pool:
                a, b = pool.map(lambda c: c[0].ask(c[1]).json(), ((alice, "ALPHA-42?"), (bob, "BETA-7?")))
            self.assertIn("ALPHA-42", a["answer"])
            self.assertIn("BETA-7", b["answer"])
        alice.wait(), bob.wait()
        order = [e["filename"][5:7] for e in log_events("ingest")[seen:]]
        self.assertEqual(order, ["a1", "b1", "a2", "b2", "a3", "a4"])

    def test_27_clear_while_indexing(self):
        seen = len(log_events("ingest"))
        with hold():
            alice.upload(slow_x=make_pdf("x"), slow_y=make_pdf("y"))
            self.assertTrue(until(lambda: len(log_events("ingest")) > seen))
            bob.upload(slow_z=make_pdf("Bob again"))
            self.assertEqual(alice.api("POST", "/reset").status_code, 200)
        bob.wait()
        self.assertEqual(alice.docs()["documents"], [])
        self.assertEqual(alice.docs()["jobs"], [])
        self.assertIn("slow_z.pdf", bob.docs()["documents"])
        self.assertEqual(sql("SELECT COUNT(*) FROM chunks WHERE user_id = ?", user_id("alice")), [(0,)])
        self.assert_files_match()

    def test_28_pdf_and_upload_limits(self):
        alice.upload(**{f"f{i}": make_pdf(f"File number {i}") for i in range(12)})
        data = alice.wait()
        self.assertEqual(len(data["documents"]), 10)
        self.assertEqual(sum("limit" in (j["error"] or "") for j in data["jobs"]), 2)
        alice.upload(f1=make_pdf("A new version of file 1"))  # replacing is allowed
        data = alice.wait()
        self.assertEqual((len(data["documents"]), data["jobs"][-1]["status"]), (10, "replaced"))
        self.assertEqual(len(bob.docs()["documents"]), 4)
        r = alice.upload(big=b"%PDF-" + b"x" * (11 * 1024 * 1024))
        self.assertEqual(r.status_code, 413)
        self.assertIn("10 MB", r.json()["error"])
        # 200 pages are allowed, 201 are not.
        bob.upload(p200=make_pdf("Only page with text", *[""] * 199), p201=make_pdf("Too long", *[""] * 200))
        jobs = {j["filename"]: j for j in bob.wait()["jobs"]}
        self.assertEqual((jobs["p200.pdf"]["state"], jobs["p200.pdf"]["pages_without_text"]), ("ready", 199))
        self.assertEqual(jobs["p201.pdf"]["error"], "This PDF has 201 pages. The limit is 200 pages.")
        self.assert_files_match()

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
        sql("UPDATE user_usage SET count = 5 WHERE user_id = ?", user_id("alice"))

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
        bob_id, seen = user_id("bob"), len(log_events("ingest"))
        alice_docs = alice.docs()["documents"]
        with hold():
            bob.upload(slow_q1=make_pdf("Bob queued"), slow_q2=make_pdf("Bob queued 2"))
            self.assertTrue(until(lambda: len(log_events("ingest")) > seen))
            admin.admin("delete", "bob")  # without confirmation nothing happens
            self.assertEqual(user_id("bob"), bob_id)
            self.assertTrue(in_database("BETA-7"))
            admin.admin("delete", "bob", confirm="yes")
        self.assertEqual(bob.api("GET", "/documents").status_code, 401)
        self.assertEqual(Client().login("bob").status_code, 401)
        time.sleep(2.5)  # the file that was being indexed must not come back
        self.assert_files_match()
        for table in ("sessions", "user_usage", "files", "chunks", "chats"):
            self.assertEqual(sql(f"SELECT COUNT(*) FROM {table} WHERE user_id = ?", bob_id), [(0,)])
        # Alice once asked for BETA-7, so her own chat may contain the word.
        self.assertLessEqual(set(in_database("BETA-7")), {"chats", "messages"})
        self.assertEqual(sql("SELECT DISTINCT user_id FROM chats WHERE title LIKE '%BETA-7%'"), [(user_id("alice"),)])
        self.assertTrue(in_database("File number 5"))
        self.assertEqual(alice.docs()["documents"], alice_docs)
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
        start_server()
        self.assert_files_match()
        alice.ask("What is in file number 5?")
        self.assertIn("File number 5", json.dumps(log_events("llm")[-1]["chunks"]))
        data = make_pdf("File number 5")
        self.assertEqual(alice.pdf(data).content, data)
        self.assertEqual(alice.docs()["documents"], before)  # still logged in
        self.assertEqual(alice.used(), used)
        self.assertEqual(Client().login("dave").status_code, 302)

    def test_43_no_server_errors(self):
        for bad in ("Traceback", " at app.py", "Unexpected error", "Maintenance failed", "problem"):
            self.assertNotIn(bad, server_log())


if __name__ == "__main__":
    unittest.main(verbosity=2)
