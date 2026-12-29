"""
Exact keyword search (SQLite FTS5, BM25 ranking) for one user's chunks, and the
fusion of its result with the meaning search.

The index lives in memory and is filled from the user's own ChromaDB collection.
So there is no second copy on disk that could get out of step or be left behind.
"""

import re
import sqlite3
import unicodedata

# Question words that say nothing about the topic.
STOP_WORDS = set(
    "a about an and any are as at be by can did do does for from give had has have how i in is it its "
    "me my of on or please s should tell that the their there this to was were what when where which who "
    "whom whose why will with would you your".split()
)


def fts_terms(question):
    """Return one FTS5 query for each word of a question.

    Everything is quoted, so the question cannot contain FTS5 commands. Codes are
    searched in both spellings: CS3451 also finds "CS 3451" and "CS-3451".
    """
    # Letters, numbers and marks, like the tokenizer below. (\w has no Tamil vowel signs.)
    text = "".join(c if c in "-./" or unicodedata.category(c)[0] in "LNM" else " " for c in question.lower())
    words = [w for w in (part.strip("-./") for part in text.split()) if w and w not in STOP_WORDS]
    queries = []
    for word, following in zip(words, words[1:] + [""]):
        parts = re.findall(r"\d+|[^\d./-]+", word)
        terms = [word, " ".join(parts), "".join(parts)]
        if word.isalpha() and following.isdigit():
            terms.append(word + following)
        queries.append(" OR ".join(f'"{t}"' for t in dict.fromkeys(terms)))
    return queries


class KeywordIndex:
    """Callers must hold app.store_lock, because all threads share the connection."""

    def __init__(self):
        self.con = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        # M* keeps vowel signs inside words (Tamil, Hindi).
        self.con.execute(
            "CREATE VIRTUAL TABLE chunks USING fts5("
            "text, chunk_id UNINDEXED, file_hash UNINDEXED, source UNINDEXED, page UNINDEXED,"
            " tokenize = \"unicode61 categories 'L* N* Co M*'\")"
        )

    def add(self, ids, texts, metadatas):
        self.con.execute("BEGIN")
        self.con.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
            [(t, i, m["file_hash"], m["source"], m["page"]) for i, t, m in zip(ids, texts, metadatas)],
        )
        self.con.execute("COMMIT")

    def delete_file(self, file_hash):
        self.con.execute("DELETE FROM chunks WHERE file_hash = ?", (file_hash,))

    def search(self, question, limit):
        """Return the best chunks, best first."""
        # A word that is in many chunks (such as "subject" in a course list) says
        # nothing, but would push the chunks with the rare words down.
        count = "SELECT COUNT(*) FROM chunks"
        most = max(3, self.con.execute(count).fetchone()[0] * 0.2)
        query = " OR ".join(
            term for term in fts_terms(question)
            if self.con.execute(f"{count} WHERE chunks MATCH ?", (term,)).fetchone()[0] <= most)
        if not query:
            return []
        rows = self.con.execute(
            "SELECT chunk_id, text, file_hash, source, page FROM chunks"
            " WHERE chunks MATCH ? ORDER BY rank LIMIT ?", (query, limit))
        return [dict(zip(("chunk_id", "text", "file_hash", "source", "page"), row)) for row in rows]


def fuse(rankings, limit, k=60):
    """Reciprocal rank fusion: a chunk scores 1 / (k + rank) in every ranking."""
    scores, chunks = {}, {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            chunks.setdefault(chunk["chunk_id"], chunk)
            scores[chunk["chunk_id"]] = scores.get(chunk["chunk_id"], 0) + 1 / (k + rank)
    # sorted() is stable, so equal scores keep the order of the first ranking.
    return [chunks[i] for i in sorted(scores, key=scores.get, reverse=True)[:limit]]
