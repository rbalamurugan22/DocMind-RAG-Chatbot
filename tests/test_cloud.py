"""End-to-end tests, part 3: restarts, limits, privacy and backup in the cloud.
See common.py for what they need.

    .\\venv\\Scripts\\python.exe tests\\test_cloud.py
"""

import glob
import os
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import httpx
import psycopg
import requests

import common
from common import (
    ROOT, STOP, TMP, URL, Client, ServerCase, bucket_files, delete_run, free_port, hold,
    in_database, log_events, make_pdf, run_create_admin, run_server, server_log, sql, start_server, stop_server, until,
    user_id, wait_for_server)

import documents
import storage
from db import DB_SCHEMA, connection_settings

admin, anna = Client(), Client()


class Tests(ServerCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        run_create_admin("boss")
        admin.login("boss")
        Client().signup("anna")
        admin.admin("approve", "anna")
        anna.login("anna")

    # ---- restarts ----
    def test_50_restart_while_indexing(self):
        pages = [f"Chapter {n} has the code OMEGA-{n}" for n in range(1, 13)]
        pages[7] += " HOLDPAGE"
        pdf = make_pdf(*pages)
        with hold():
            anna.upload(book=pdf)
            self.assertTrue(until(lambda: log_events("page") and log_events("page")[-1]["number"] == 8))
            page, chunks, state = sql("SELECT page, chunks_added, state FROM files WHERE filename = 'book.pdf'")[0]
            self.assertEqual((page, chunks, state), (7, 7, "indexing"))
            job, = [j for j in anna.docs()["jobs"] if j["filename"] == "book.pdf"]
            self.assertEqual((job["state"], job["page"], job["total_pages"]), ("indexing", 8, 12))
            # Half a file is never listed, searched or opened.
            self.assertEqual(anna.docs()["documents"], [])
            self.assertIn("still being indexed", anna.ask("OMEGA-3?").json()["answer"])
            self.assertEqual(anna.pdf(pdf).status_code, 404)
            stop_server()
        seen = len(log_events("page"))
        start_server()
        data = anna.wait()
        self.assertEqual(data["documents"], ["book.pdf"])
        self.assertEqual([e["number"] for e in log_events("page")[seen:]], [8, 9, 10, 11, 12])  # goes on, not again
        self.assertEqual(sql("SELECT page, COUNT(*) FROM chunks WHERE user_id = ? GROUP BY page ORDER BY page",
                             user_id("anna")), [(n, 1) for n in range(1, 13)])
        for n in (3, 8, 12):
            self.assertEqual(anna.ask(f"OMEGA-{n}?").json()["sources"][0]["page"], n)
        self.assertEqual(anna.pdf(pdf).content, pdf)
        self.assert_files_match()

    def test_51_restart_while_uploading(self):
        with hold():
            with ThreadPoolExecutor(1) as pool:
                job = pool.submit(anna.upload, holdupload=make_pdf("HOLDUPLOAD text"))
                self.assertTrue(until(lambda: sql("SELECT 1 FROM files WHERE state = 'uploading'")))
                stop_server()
                self.assertTrue(job.exception())  # the browser was not told that it worked
        start_server()
        job, = [j for j in anna.wait()["jobs"] if j["filename"] == "holdupload.pdf"]
        self.assertEqual(job["error"], documents.INTERRUPTED)
        self.assertEqual(anna.docs()["documents"], ["book.pdf"])
        # Its place in the bucket is cleaned a bit later, in case the upload was still running.
        wait, = sql("SELECT not_before - extract(epoch FROM now()) FROM pdf_cleanup")
        self.assertTrue(500 < wait[0] <= 600)
        sql("UPDATE pdf_cleanup SET not_before = 0")
        self.assert_files_match()

    def test_52_normal_stop_hands_over_at_once(self):
        with hold():
            anna.upload(slow_stop=make_pdf("Stop here"))
            self.assertTrue(until(lambda: sql("SELECT 1 FROM files WHERE state = 'indexing'")))
            open(STOP, "w").close()  # the test server sends itself SIGTERM, as Render does
            common.server.wait(20)
            os.remove(STOP)
        self.assertEqual(sql("SELECT * FROM instances WHERE seen_at > now() - interval '3 seconds'"), [])
        start_server()
        self.assertIn("slow_stop.pdf", anna.wait()["documents"])

    def test_53_file_that_always_crashes_the_server(self):
        with hold():
            anna.upload(slow_crash=make_pdf("Never finished"))
            self.assertTrue(until(lambda: sql("SELECT 1 FROM files WHERE state = 'indexing'")))
            sql("UPDATE files SET attempts = 3 WHERE state = 'indexing'")  # as after three crashes
            stop_server()
        start_server()
        job, = [j for j in anna.wait()["jobs"] if j["filename"] == "slow_crash.pdf"]
        self.assertIn("could not be indexed", job["error"])
        self.assert_files_match()

    def test_54_two_copies_during_a_deploy(self):
        port, seen = free_port(), len(log_events("ingest"))
        second = run_server(PORT=port)
        try:
            wait_for_server(second, f"http://127.0.0.1:{port}")
            anna.upload(**{f"twin{i}": make_pdf(f"Twin {i}") for i in range(5)})
            data = anna.wait()
        finally:
            second.kill()
            second.wait()
        self.assertEqual(sum(n.startswith("twin") for n in data["documents"]), 5)
        self.assertEqual(sorted(e["filename"] for e in log_events("ingest")[seen:]), [f"twin{i}.pdf" for i in range(5)])
        self.assertEqual(sql("SELECT COUNT(*) FROM chunks WHERE text LIKE 'Twin%'"), [(5,)])

    def test_55_storage_problems(self):
        with open(os.path.join(TMP, "no_storage"), "w"):
            pass
        try:
            job, = anna.upload(lost=make_pdf("Lost")).json()["jobs"]
            self.assertEqual((job["state"], job["error"]), ("error", "The file could not be saved. Upload it again."))
            r = anna.api("GET", "/pdf/" + anna.docs()["files"][0])
            self.assertEqual(r.status_code, 503)
        finally:
            os.remove(os.path.join(TMP, "no_storage"))
        # Reading fails twice during indexing: it waits and tries again.
        with open(os.path.join(TMP, "fail_load"), "w"):
            pass
        anna.upload(retry=make_pdf("Try again"))
        self.assertTrue(until(lambda: sql("SELECT 1 FROM files WHERE not_before > 0 AND state = 'queued'")))
        os.remove(os.path.join(TMP, "fail_load"))
        sql("UPDATE files SET not_before = 1 WHERE state = 'queued'")
        self.assertIn("retry.pdf", anna.wait()["documents"])
        sql("UPDATE pdf_cleanup SET not_before = 0")
        self.assert_files_match()

    def test_56_questions_go_first(self):
        anna.api("POST", "/reset")
        anna.upload(first=make_pdf("The delta code is DELTA-5 for Anna"))
        anna.wait()
        page = lambda: sql("SELECT page FROM files WHERE filename = 'long.pdf'")[0][0]
        anna.upload(long=make_pdf(*[f"Page {n} text" for n in range(1, 61)]))
        self.assertTrue(until(lambda: page() > 2))
        chat = anna.leave("VERYSLOW DELTA-5")  # takes several seconds
        time.sleep(1)  # the page that was already started may be finished
        before = page()
        time.sleep(3)
        self.assertTrue(anna.chat(chat)["messages"][0]["writing"])
        self.assertEqual(page(), before)
        anna.finished(chat, 60)
        self.assertTrue(until(lambda: page() > before + 3))  # goes on afterwards
        self.assertEqual(len(anna.wait()["documents"]), 2)

    # ---- limits for the whole app, signup and login ----
    def test_60_app_storage_limits(self):
        for setting, name in (("MAX_APP_STORAGE_MB", "full1"), ("MAX_DATABASE_MB", "full2")):
            port = free_port()
            small = run_server(PORT=port, **{setting: "1"})
            try:
                wait_for_server(small, f"http://127.0.0.1:{port}")
                r = anna.http.post(f"http://127.0.0.1:{port}/upload", headers={"X-CSRF-Token": anna.csrf},
                                   files=[("files", (name + ".pdf", make_pdf("Big", padding=1024 * 1024)))])
                self.assertEqual(r.json()["jobs"][0]["error"], documents.APP_FULL_MESSAGE)
            finally:
                small.kill()
                small.wait()
        self.assert_files_match()

    def test_61_repeated_signups_and_logins(self):
        c = Client("203.0.113.5")
        codes = [c.signup(f"many{n}").status_code for n in range(11)]
        self.assertEqual(codes, [302] * 10 + [429])
        self.assertEqual(sql("SELECT COUNT(*) FROM users WHERE username LIKE 'many%'"), [(10,)])
        self.assertEqual(Client("203.0.113.6").signup("other_address").status_code, 302)
        # Different names from one address: 25 wrong logins, then a pause.
        codes = [c.login(f"guess{n}", "wrong password").status_code for n in range(26)]
        self.assertEqual(codes, [401] * 25 + [429])
        self.assertEqual(c.login("anna").status_code, 429)
        self.assertEqual(Client("203.0.113.6").login("anna").status_code, 302)
        # IPv6: a whole /64 block counts as one address.
        codes = [Client(f"2001:db8::{n + 1:x}").login("nobody_here", "x").status_code for n in range(4)]
        self.assertEqual(sql("SELECT MAX(count) FROM attempts WHERE kind = 'login' AND count < 25"), [(4,)])
        # Correct logins are not counted.
        good = Client("203.0.113.7")
        for _ in range(3):
            self.assertEqual(good.login("anna").status_code, 302)
        # Admin, Anna, and the two addresses above that only logged in correctly.
        self.assertEqual(sql("SELECT COUNT(*) FROM attempts WHERE kind = 'login' AND count = 0"), [(4,)])
        self.assertEqual(in_database("203.0.113"), [])  # addresses are not stored
        sql("UPDATE attempts SET reset_at = 1")
        self.assertEqual(c.login("anna").status_code, 302)

    def test_62_signup_limit_of_the_whole_app(self):
        sql("DELETE FROM attempts")
        self.assertEqual(Client().signup("before_full").status_code, 302)
        sql("UPDATE attempts SET count = 40 WHERE count = 1")
        r = Client().signup("after_full")
        self.assertEqual(r.status_code, 429)
        sql("DELETE FROM attempts")

    def test_63_https_settings(self):
        """The settings that Render uses, without ALLOW_HTTP."""
        port = free_port()
        url = f"http://127.0.0.1:{port}"
        safe = run_server(PORT=port, ALLOW_HTTP="")
        try:
            wait_for_server(safe, url)
            r = requests.get(url + "/login")
            cookie = r.headers["Set-Cookie"]
            for part in ("__Host-docmind=", "Secure", "HttpOnly", "Path=/", "SameSite=Lax"):
                self.assertIn(part, cookie)
            self.assertNotIn("Domain", cookie)
            self.assertIn("max-age", r.headers["Strict-Transport-Security"])
            self.assertEqual(requests.get(url + "/healthz").text, "ok")
            self.assertNotIn("Set-Cookie", requests.get(url + "/healthz").headers)
        finally:
            safe.kill()
            safe.wait()

    def test_64_settings_are_required(self):
        for name, value, message in (("SECRET_KEY", "", "SECRET_KEY is missing"), ("SECRET_KEY", "short", "at least 32"),
                                     ("DATABASE_URL", "", "DATABASE_URL is missing"),
                                     ("DATABASE_URL", "postgresql://u:hidden-pw@", "not a valid Postgres address")):
            r = subprocess.run([sys.executable, "-c", "import app; app.db.pool()"], cwd=ROOT, capture_output=True,
                               text=True, env={**os.environ, name: value}, timeout=120)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(message, r.stderr)
            self.assertNotIn("hidden-pw", r.stderr + r.stdout)

    def test_65_database_address(self):
        s = connection_settings("postgresql://postgres.abc:p@ss:w#rd/?x@host.example:5432/postgres")
        self.assertEqual((s["user"], s["password"], s["host"], s["port"], s["dbname"], s["sslmode"]),
                         ("postgres.abc", "p@ss:w#rd/?x", "host.example", "5432", "postgres", "require"))
        s = connection_settings("postgresql://postgres.abc:p%40ss@host.example:6543/postgres?a=b")
        self.assertEqual((s["password"], s["port"]), ("p@ss", "6543"))

    # ---- nobody gets around the app ----
    def test_70_database_is_closed_to_the_public_api(self):
        self.assertEqual(sql("SELECT relname FROM pg_class WHERE relnamespace = ?::regnamespace AND relkind = 'r'"
                             " AND NOT relrowsecurity", DB_SCHEMA), [])
        self.assertEqual(sql("SELECT * FROM pg_policies WHERE schemaname = ?", DB_SCHEMA), [])
        self.assertEqual(sql("SELECT tablename FROM pg_tables WHERE schemaname = 'public'"), [])
        con = psycopg.connect(**{**connection_settings(os.environ["DATABASE_URL"]), "autocommit": False})
        for role in ("anon", "authenticated"):
            for table in ("users", "files", "chunks", "chats", "messages"):
                with self.assertRaises(psycopg.errors.InsufficientPrivilege):
                    con.execute(f"SET LOCAL ROLE {role}")
                    con.execute(f"SELECT * FROM {DB_SCHEMA}.{table}")
                con.rollback()
            # Even with permissions given by mistake, no row is visible.
            con.execute(f"GRANT USAGE ON SCHEMA {DB_SCHEMA} TO {role}")
            con.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA {DB_SCHEMA} TO {role}")
            con.execute(f"SET LOCAL ROLE {role}")
            self.assertEqual(con.execute(f"SELECT COUNT(*) AS n FROM {DB_SCHEMA}.users").fetchone()["n"], 0)
            con.rollback()
        con.close()
        rest = os.environ["SUPABASE_URL"].rstrip("/") + "/rest/v1/users"
        for headers in ({}, {"apikey": "wrong"}, {"apikey": os.environ["SUPABASE_SECRET_KEY"]}):
            r = httpx.get(rest, headers={**headers, "Accept-Profile": DB_SCHEMA})
            self.assertGreaterEqual(r.status_code, 400, "the public API must not serve the schema")
            self.assertNotIn("password_hash", r.text)

    def test_71_pdfs_are_closed_to_the_public(self):
        name = sorted(bucket_files())[0]
        self.assertTrue(storage.load(name))
        self.assertFalse(storage._call("GET", f"/bucket/{storage.BUCKET}").json()["public"])
        base = os.environ["SUPABASE_URL"].rstrip("/") + "/storage/v1/object"
        for path in (f"/public/{storage.BUCKET}/{name}", f"/authenticated/{storage.BUCKET}/{name}", f"/{storage.BUCKET}/{name}"):
            for headers in ({}, {"apikey": "wrong"}, {"Authorization": "Bearer wrong"}):
                r = httpx.get(base + path, headers=headers)
                self.assertGreaterEqual(r.status_code, 400, path)
                self.assertNotIn(b"%PDF", r.content)
        self.assertEqual(sql("SELECT * FROM pg_policies WHERE schemaname = 'storage'"), [])
        # A bucket that was made public by mistake is closed at the next start.
        storage._call("PUT", f"/bucket/{storage.BUCKET}", json={"public": True})
        storage.init_bucket()
        self.assertFalse(storage._call("GET", f"/bucket/{storage.BUCKET}").json()["public"])

    def test_72_secrets_do_not_reach_the_browser(self):
        secrets = [os.environ[n] for n in ("SUPABASE_SECRET_KEY", "DATABASE_URL", "SECRET_KEY", "SUPABASE_URL")]
        secrets.append(connection_settings(os.environ["DATABASE_URL"])["password"])
        pages = [anna.http.get(URL + p) for p in ("/", "/login", "/documents", "/chats", "/static/script.js", "/pdf/x")]
        pages += [anna.api("GET", "/pdf/" + anna.docs()["files"][0]), admin.http.get(URL + "/admin")]
        sent = "".join(r.text + str(r.headers) for r in pages) + server_log()
        for n, secret in enumerate(secrets):
            self.assertFalse(secret in sent, f"secret number {n} was sent or logged")  # without printing it

    # ---- backup ----
    def test_80_backup_and_restore(self):
        anna.ask("DELTA-5 for the backup")
        run = lambda *args, **env: subprocess.run(
            [sys.executable, os.path.join(ROOT, "backup.py"), *args], capture_output=True, text=True,
            env={**os.environ, **env}, timeout=180)
        r = run()
        self.assertEqual(r.returncode, 0, r.stderr)
        folder, = glob.glob(os.path.join(os.environ["BACKUP_DIR"], "docmind-*"))
        self.assertEqual(set(os.listdir(os.path.join(folder, "pdfs"))), bucket_files())
        r = run("restore", folder)
        self.assertIn("already has users", r.stderr)
        new = {"DB_SCHEMA": DB_SCHEMA + "_r", "STORAGE_BUCKET": storage.BUCKET + "-r"}
        try:
            r = run("restore", folder, **new)
            self.assertEqual(r.returncode, 0, r.stderr)
            for table in ("users", "files", "chunks", "chats", "messages", "sources", "user_usage"):
                rows = [sql(f"SELECT t::text FROM {schema}.{table} t ORDER BY 1") for schema in (DB_SCHEMA, new["DB_SCHEMA"])]
                self.assertEqual(*rows)
                self.assertTrue(rows[0], table)
            self.assertEqual(bucket_files(new["STORAGE_BUCKET"]), bucket_files())
            # The restored copy works, also for new data.
            port = free_port()
            url, copy = f"http://127.0.0.1:{port}", run_server(PORT=port, **new)
            try:
                wait_for_server(copy, url)
                r = anna.http.post(url + "/chat", headers={"X-CSRF-Token": anna.csrf}, json={"question": "DELTA-5"})
                self.assertEqual(r.status_code, 401)  # login sessions are not in a backup
                c = Client()
                with common.mock.patch.object(common, "URL", url):
                    self.assertEqual(c.login("anna").status_code, 302)
                    self.assertIn("DELTA-5", c.ask("DELTA-5?").json()["answer"])
                    c.upload(new=make_pdf("New after the restore"))
                    self.assertIn("new.pdf", c.wait()["documents"])
            finally:
                copy.kill()
                copy.wait()
        finally:
            delete_run(new["DB_SCHEMA"], new["STORAGE_BUCKET"])

    def test_99_no_server_errors(self):
        for bad in ("Traceback", "Unexpected error", "Maintenance failed", "problem"):
            self.assertNotIn(bad, server_log())


if __name__ == "__main__":
    unittest.main(verbosity=2)
