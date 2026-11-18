"""Read-only BM25 search over a robot's knowledge index (rank_bm25 BM25Okapi, Lucene idf).

tokenize: words and numbers; snake_case, camelCase and punctuation split; lowercased; a small stopword list dropped;
light suffix stemming (-ing, -ed, plural -s); a few ROS abbreviations also add their long form (cmd -> command).
A chunk's search tokens are its text's tokens plus the tokens (key, value, note) of the facts that lie inside it
(else of the facts whose first line it holds), so a chunk is found through what the extractors know about it.
idf is log(1 + (N - n + 0.5) / (n + 0.5)), always positive: BM25Okapi's own idf is 0 or negative for a word in
half the documents or more, which hides exact hits in a small index. A result needs a score above 0, i.e. at least
one query word in the document. search / search_facts load the index through index.load_index, so a stale index
is refused, never served.
"""
import json
import math
import re

from rank_bm25 import BM25Okapi

from .index import load_index

STOPWORDS = frozenset(
    "a an and are as at be by can could did do does doing for from has have how i if in into is it its me my of on "
    "or our should so than that the their them then there these they this those to us use used uses using was we "
    "were what when where which who why will with would you your".split()
)
EXPANSIONS = {"cmd": "command", "vel": "velocity", "msg": "message", "srv": "service", "ser": "serial",
              "param": "parameter", "params": "parameter", "pub": "publisher", "sub": "subscription"}
_RAW_RE = re.compile(r"\d+(?:\.\d+)+|\d+|[A-Za-z]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+")


def _stem(word):
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 5 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text):
    """Search tokens of a text, in order (see the module docstring)."""
    out = []
    for raw in _RAW_RE.findall(text or ""):
        parts = [raw] if raw[0].isdigit() else _CAMEL_RE.findall(raw)
        for part in parts:
            word = part.lower()
            if word in STOPWORDS:
                continue
            out.append(word if word[0].isdigit() else _stem(word))
            if word in EXPANSIONS:
                out.append(EXPANSIONS[word])
    return out


def _value_text(value):
    return value if isinstance(value, str) else json.dumps(value)


def fact_tokens(fact):
    return tokenize(" ".join([fact["key"], _value_text(fact["value"]), fact.get("note") or ""]))


def _facts_by_chunk(chunks, facts):
    """{chunk index: [facts]}: a fact goes to the chunks that contain it, else to the chunk holding its first line."""
    out = {}
    for fact in facts:
        src = fact["source"]
        same = [i for i, c in enumerate(chunks) if c["repo"] == src["repo"] and c["path"] == src["path"]]
        inside = [i for i in same if chunks[i]["line_start"] <= src["line_start"]
                  and src["line_end"] <= chunks[i]["line_end"]]
        holding = [i for i in same if chunks[i]["line_start"] <= src["line_start"] <= chunks[i]["line_end"]]
        for i in inside or holding[:1]:
            out.setdefault(i, []).append(fact)
    return out


def _bm25_scores(corpus, query_tokens):
    """BM25Okapi scores of every document, with the always-positive idf; [] when nothing can match."""
    if not corpus or not query_tokens or not any(corpus):
        return []
    bm25 = BM25Okapi(corpus)
    n_docs = len(corpus)
    df = {}
    for doc in corpus:
        for word in set(doc):
            df[word] = df.get(word, 0) + 1
    bm25.idf = {word: math.log(1 + (n_docs - n + 0.5) / (n + 0.5)) for word, n in df.items()}
    return list(bm25.get_scores(query_tokens))


def _top(items, scores, k):
    ranked = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))
    return [(items[i], float(scores[i])) for i in ranked[:k]]


def rank_chunks(doc, query, k):
    """Top-k chunks of an index document: [{repo, path, lines, kind, symbol, text, score}], best first."""
    chunks = doc["chunks"]
    attached = _facts_by_chunk(chunks, doc["facts"])
    corpus = [tokenize(c["text"]) + [t for f in attached.get(i, []) for t in fact_tokens(f)]
              for i, c in enumerate(chunks)]
    hits = _top(chunks, _bm25_scores(corpus, tokenize(query)), k)
    return [{"repo": c["repo"], "path": c["path"], "lines": [c["line_start"], c["line_end"]], "kind": c["kind"],
             "symbol": c["symbol"], "text": c["text"], "score": round(score, 4)} for c, score in hits]


def rank_facts(doc, query, k):
    """Top-k facts of an index document matching the query: the fact dicts plus "score", best first."""
    facts = doc["facts"]
    hits = _top(facts, _bm25_scores([fact_tokens(f) for f in facts], tokenize(query)), k)
    return [{**fact, "score": round(score, 4)} for fact, score in hits]


def search(root, robot_id, query, k, profile):
    """Top-k chunks for a query over the robot's stored index; KnowledgeError when it is missing or stale."""
    return rank_chunks(load_index(root, robot_id, profile), query, k)


def search_facts(root, robot_id, query, k, profile):
    """Top-k facts for a query over the robot's stored index; KnowledgeError when it is missing or stale."""
    return rank_facts(load_index(root, robot_id, profile), query, k)
