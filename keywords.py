"""
Exact keyword search in Postgres, and its combination with the meaning search.

Postgres' own text parser splits codes such as CS-3451 and Tamil words badly, so the
words are split here and given to Postgres ready-made.
"""

import re
import unicodedata

# Question words that say nothing about the topic.
STOP_WORDS = set(
    "a about an and any are as at be by can did do does for from give had has have how i in is it its "
    "me my of on or please s should tell that the their there this to was were what when where which who "
    "whom whose why will with would you your".split()
)


def words_of(text):
    """Split into small-letter words of letters, numbers and marks (Tamil vowel signs)."""
    out = []
    for c in unicodedata.normalize("NFC", text.lower()):
        base = unicodedata.normalize("NFD", c)[0]
        c = base if base.isascii() else c  # é is found as e
        out.append(c if unicodedata.category(c)[0] in "LNM" else " ")
    return [w[:100] for w in "".join(out).split()]


def text_vector(words):
    """The words with their positions, as a Postgres tsvector."""
    # The words have only letters, numbers and marks, so nothing can end the quotes.
    return " ".join(f"'{w}':{n}" for n, w in enumerate(words, start=1))


def _phrase(term):
    return " <-> ".join(f"'{w}'" for w in words_of(term))


def question_terms(question):
    """Return one tsquery for each word of a question. Codes are searched in both
    spellings: CS3451 also finds "CS 3451" and "CS-3451"."""
    text = "".join(c if c in "-./" or unicodedata.category(c)[0] in "LNM" else " " for c in question.lower())
    words = [w for w in (part.strip("-./") for part in text.split()) if w and w not in STOP_WORDS]
    queries = []
    for word, following in zip(words, words[1:] + [""]):
        parts = re.findall(r"\d+|[^\d./-]+", word)
        terms = [word, " ".join(parts), "".join(parts)]
        if word.isalpha() and following.isdigit():
            terms.append(word + following)
        phrases = dict.fromkeys(filter(None, map(_phrase, terms)))
        if phrases:
            queries.append(" | ".join(f"({p})" for p in phrases))
    return queries


# BM25 over the active chunks of one user. A word that is in many chunks (such as
# "subject" in a course list) says nothing, but would push the rare words down.
SEARCH = """
WITH mine AS MATERIALIZED (
    SELECT c.id, c.words, c.keywords, f.file_hash, f.filename AS source
    FROM chunks c JOIN files f ON f.id = c.file_id AND f.user_id = c.user_id
    WHERE c.user_id = %(user_id)s AND f.active
), total AS (SELECT COUNT(*) AS n, AVG(words) AS words FROM mine
), hits AS (
    SELECT q.nr, m.id, m.words FROM unnest(%(terms)s::text[]) WITH ORDINALITY AS q(term, nr)
    JOIN mine m ON m.keywords @@ q.term::tsquery
), rare AS (
    SELECT nr, COUNT(*) AS d FROM hits GROUP BY nr
    HAVING COUNT(*) <= GREATEST(3, (SELECT n FROM total) * 0.2)
), best AS (
    SELECT h.id, SUM(GREATEST(ln((t.n - r.d + 0.5) / (r.d + 0.5)), 0.000001)
                     * 2.2 / (1 + 1.2 * (0.25 + 0.75 * h.words / t.words))) AS score
    FROM hits h JOIN rare r USING (nr) CROSS JOIN total t GROUP BY h.id
    ORDER BY score DESC, h.id LIMIT %(limit)s
)
SELECT c.id AS chunk_id, c.text, c.page, m.file_hash, m.source
FROM best JOIN mine m USING (id) JOIN chunks c ON c.id = best.id AND c.user_id = %(user_id)s
ORDER BY score DESC, c.id
"""


def fuse(rankings, limit, k=60):
    """Reciprocal rank fusion: a chunk scores 1 / (k + rank) in every ranking."""
    scores, chunks = {}, {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            chunks.setdefault(chunk["chunk_id"], chunk)
            scores[chunk["chunk_id"]] = scores.get(chunk["chunk_id"], 0) + 1 / (k + rank)
    # sorted() is stable, so equal scores keep the order of the first ranking.
    return [chunks[i] for i in sorted(scores, key=scores.get, reverse=True)[:limit]]
