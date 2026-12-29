"""
The original PDFs in a private Supabase Storage bucket.

The bucket has no public address and no access rules, so a file can only be read
with the server's secret key. Users get their PDFs through the app, which checks
the owner first (see documents.find_pdf).
"""

import logging
from functools import lru_cache

import httpx

from db import db, env, required

log = logging.getLogger("app")
BUCKET = env("STORAGE_BUCKET", "docmind-pdfs")


class StorageError(Exception):
    """Storage could not be reached or refused the request. Worth another try."""


@lru_cache(maxsize=None)
def client():
    key = required("SUPABASE_SECRET_KEY")
    if key.startswith("sb_publishable_"):
        raise SystemExit("SUPABASE_SECRET_KEY is the publishable key. Use the secret key (sb_secret_...).")
    headers = {"apikey": key, "User-Agent": "docmind-server"}
    if key.startswith("eyJ"):  # the older service_role key
        headers["Authorization"] = f"Bearer {key}"
    return httpx.Client(
        base_url=required("SUPABASE_URL").rstrip("/") + "/storage/v1", headers=headers,
        timeout=httpx.Timeout(60, connect=15), limits=httpx.Limits(max_connections=10))


def _call(method, path, ok=(200,), **kw):
    try:
        r = client().request(method, path, **kw)
    except httpx.HTTPError as e:
        raise StorageError(type(e).__name__) from None  # the message could contain the address
    if r.status_code not in ok:
        raise StorageError(f"status {r.status_code}")
    return r


def init_bucket():
    """Create the private bucket, or make sure that an existing one is private."""
    settings = {"public": False, "allowed_mime_types": ["application/pdf"]}
    r = _call("GET", f"/bucket/{BUCKET}", ok=(200, 400, 404))
    if r.status_code != 200:
        _call("POST", "/bucket", json={"id": BUCKET, "name": BUCKET, **settings})
    elif r.json().get("public"):
        _call("PUT", f"/bucket/{BUCKET}", json=settings)


def save(stored, data):
    _call("POST", f"/object/{BUCKET}/{stored}", content=data,
          headers={"Content-Type": "application/pdf", "Cache-Control": "no-store", "x-upsert": "true"})


def load(stored):
    """Return the bytes, or None if the file does not exist."""
    r = _call("GET", f"/object/authenticated/{BUCKET}/{stored}", ok=(200, 400, 404))
    return r.content if r.status_code == 200 else None


def open_stream(stored, byte_range=None):
    """Return an open response, so a PDF is passed on without keeping it in memory."""
    headers = {"Accept-Encoding": "identity"}
    if byte_range:
        headers["Range"] = byte_range
    try:
        return client().send(
            client().build_request("GET", f"/object/authenticated/{BUCKET}/{stored}", headers=headers), stream=True)
    except httpx.HTTPError as e:
        raise StorageError(type(e).__name__) from None


def sweep():
    """Delete the PDFs that are listed in pdf_cleanup. What fails stays listed."""
    while True:
        with db() as con:
            names = [r["stored"] for r in con.execute(
                "SELECT stored FROM pdf_cleanup WHERE not_before <= extract(epoch FROM now()) LIMIT 100")]
        if not names:
            return
        try:
            _call("DELETE", f"/object/{BUCKET}", json={"prefixes": names})
        except StorageError as e:
            log.warning("PDFs could not be deleted yet (%s); trying again later.", e)
            return
        with db() as con:
            con.execute("DELETE FROM pdf_cleanup WHERE stored = ANY(%s)", (names,))
