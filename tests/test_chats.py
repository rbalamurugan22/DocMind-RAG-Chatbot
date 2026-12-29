"""End-to-end tests, part 2: saved chats. See common.py for what they need.

    .\\venv\\Scripts\\python.exe tests\\test_chats.py
"""

import json
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from common import (
    URL, Client, ServerCase, file_hash, in_database, log_events, make_pdf, run_create_admin, server_log, sql, start_server,
    stop_server, user_id)

import chats

admin, anna, ben = Client(), Client(), Client()
ANNA_PDF = make_pdf("Intro page", "The delta code is DELTA-5 for Anna")
BEN_PDF = make_pdf("The kappa code is KAPPA-9 for Ben")


class Tests(ServerCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        run_create_admin("boss")
        admin.login("boss")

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
        self.assertEqual(in_database("DELTA-5 to rename"), [])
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
        # The new copy waits until the old one is surely gone.
        message, = anna.finished(cut)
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
        self.assertTrue(in_database("KAPPA-9"))
        anna_chats = anna.chats()
        admin.admin("delete", "ben", confirm="yes")
        time.sleep(3)  # the unfinished answer must not come back
        self.assertEqual(sql("SELECT COUNT(*) FROM chats WHERE user_id = ?", ben_id), [(0,)])
        self.assertEqual(sql("SELECT COUNT(*) FROM messages WHERE question LIKE '%KAPPA%'"), [(0,)])
        self.assertEqual(in_database("KAPPA-9"), [])
        self.assertEqual(anna.chats(), anna_chats)

    def test_99_no_server_errors(self):
        for bad in ("Traceback", "Unexpected error", "Maintenance failed", "problem"):
            self.assertNotIn(bad, server_log())


if __name__ == "__main__":
    unittest.main(verbosity=2)
