"""Runs the real app with a fake LLM, so tests never use the Gemini quota.

Started by common.py, which sets a new schema and bucket in the test project.
"""

import json
import os
import re
import signal
import sys
import threading
import time

TEST_DIR = os.getenv("TEST_DIR")
if not (TEST_DIR and os.getenv("DB_SCHEMA", "").startswith("test_") and os.getenv("STORAGE_BUCKET", "").startswith("test-")):
    sys.exit("Run test_app.py instead. This file must not use the real database.")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app  # noqa: E402
import documents  # noqa: E402
import storage  # noqa: E402


def log(**event):
    with open(os.path.join(TEST_DIR, "log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


class FakeAPIError(Exception):
    def __init__(self, code, text):
        super().__init__(text)
        self.code = code


failed_once = set()


def fake_gemini(prompt):
    """Yield the reply in pieces of 3 characters, like a very slow stream."""
    question = json.loads(prompt)["question"]
    reply = fake_reply(prompt)
    if "CUTOFF" in question:
        reply = reply[:-6]
    for i in range(0, len(reply), 3):
        if "MIDFAIL" in question and i > len(reply) - 12:
            raise FakeAPIError(500, "server error")
        if "SLOWSTREAM" in question:
            time.sleep(0.05)
        if "VERYSLOW" in question:
            time.sleep(0.5)
        yield reply[i:i + 3]


def fake_reply(prompt):
    data = json.loads(prompt)
    question = data["question"]
    log(event="llm", question=question, chunks=data["chunks"])
    if "SLOWLLM" in question:
        time.sleep(0.5)
    if "FAILLLM" in question:
        raise FakeAPIError(500, "server error")
    if "RATELIMIT" in question:
        raise FakeAPIError(429, "RESOURCE_EXHAUSTED per minute")
    if "DAYQUOTA" in question:
        raise FakeAPIError(429, "GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    if "RATEONCE" in question and question not in failed_once:
        failed_once.add(question)
        raise FakeAPIError(429, "RESOURCE_EXHAUSTED per minute")
    if "BADJSON" in question:
        return "not json"
    # "Answer" with the chunk that contains the code word of the question.
    words = re.findall(r"\b[A-Z]+-[A-Z0-9]+\b", question)
    used = [c for c in data["chunks"] if any(w in c["text"] for w in words)]
    answer = used[0]["text"] if used else ""
    if "LABELS" in question:
        answer = f'Say "hi" \\ \U0001f600 [CHUNK-1] vitamin C\nnext (CHUNK-12). ' + answer
    reply = {
        "found": bool(used),
        "used_ids": [c["id"] for c in used] + ["CHUNK-999"],
        "answer": answer,
    }
    if "BADIDS" in question:
        reply = {"found": True, "used_ids": ["CHUNK-999", "../x"], "answer": "Made-up text"}
    if "OTHERORDER" in question:
        reply = dict(reversed(reply.items()))
    return json.dumps(reply)


class FakeClient:
    """Only for the warm-up, which must not contact Google in the tests."""

    class models:
        @staticmethod
        def get(model):
            log(event="warm", model=model)


def wanted(name):
    """The tests switch things on by creating a file."""
    return os.path.exists(os.path.join(TEST_DIR, name))


def wait_while_held():
    while wanted("hold"):
        time.sleep(0.05)


def patch(module, name):
    def decorate(replacement):
        real = getattr(module, name)
        setattr(module, name, lambda *a, **kw: replacement(real, *a, **kw))
    return decorate


@patch(documents, "_index")
def index(real, file):
    log(event="ingest", filename=file["filename"])
    if file["filename"].startswith("slow"):
        wait_while_held()
    return real(file)


@patch(documents, "_read_page")
def read_page(real, reader, number):
    log(event="page", number=number)
    text = real(reader, number)
    if "HOLDPAGE" in text:
        wait_while_held()
    return text


@patch(storage, "_call")
def call(real, method, path, **kw):
    if "/object/" in path and wanted("no_storage"):
        raise storage.StorageError("test")
    if b"HOLDUPLOAD" in (kw.get("content") or b""):
        wait_while_held()
    return real(method, path, **kw)


@patch(storage, "load")
def load(real, stored):
    if wanted("fail_load"):
        raise storage.StorageError("test")
    return real(stored)


@patch(storage, "open_stream")
def open_stream(real, *args):
    if wanted("no_storage"):
        raise storage.StorageError("test")
    return real(*args)


def stop_on_request():
    while not wanted("stop"):
        time.sleep(0.2)
    signal.raise_signal(signal.SIGTERM)


threading.Thread(target=stop_on_request, daemon=True).start()
app.LLM_PROVIDER = "gemini"
app.GEMINI_API_KEY = "fake"
app.RATE_LIMIT_WAITS = (0.1, 0.1)
app.call_gemini = fake_gemini
app.gemini_client = FakeClient
app.main()
