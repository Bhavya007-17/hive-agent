"""Chunking, tokens and BM25 search (Phase A3).

Falsification first: a brace inside a string or comment must not end a C function early, a binary file is not a
chunk, a chunk that only a fact inside it can match is found only because of that fact, and search REFUSES a stale
index. Fixture documents are built in memory in the index contract format.
"""
import pytest

from hive_agent.knowledge import chunks as kchunks
from hive_agent.knowledge import index as kindex
from hive_agent.knowledge import search as ksearch
from hive_agent.knowledge.errors import KnowledgeError

from test_knowledge_fixtures import dedent, make_root, set_fleet_commit

C1 = "c" * 40


# ---------------------------------------------------------------- tokens


def test_tokenize_splits_lowercases_stems_and_drops_stopwords():
    assert ksearch.tokenize("What does the car do if commands stop arriving?") == ["car", "command", "stop", "arriv"]
    assert ksearch.tokenize("cmd_vel_callback") == ["cmd", "command", "vel", "velocity", "callback"]
    assert ksearch.tokenize("setLeftMotor HTTPServer") == ["set", "left", "motor", "http", "server"]
    assert ksearch.tokenize("Serial.begin(9600); 0.2032") == ["serial", "begin", "9600", "0.2032"]
    assert ksearch.tokenize("") == []


# ---------------------------------------------------------------- chunks


PY = dedent("""
    import os

    CONST = 1


    class Thing:
        \"\"\"doc\"\"\"

        def a(self):
            return 1

        @property
        def b(self):
            return 2


    def main():
        print(Thing().a())


    if __name__ == '__main__':
        main()
""")


def spans(chunks):
    return [(c["kind"], c["symbol"], c["line_start"], c["line_end"]) for c in chunks]


def test_python_chunks_per_function_method_class_and_module_rest():
    assert spans(kchunks.chunk_file("x.py", PY)) == [
        ("window", None, 1, 5),
        ("class", "Thing", 6, 8),
        ("function", "Thing.a", 9, 10),
        ("function", "Thing.b", 12, 14),
        ("function", "main", 17, 18),
        ("window", None, 19, 22),
    ]


C_SRC = dedent("""
    #include "x.h"
    // a stray } in a comment: void ghost() {
    static const char *msg = "}{";
    void first(int a) {
      if (a) { puts("}"); }
      /* } */
      char c = '}';
    }
    class Node : public Base {
     public:
      Node() : Base("n") {
        init();
      }
      int value() const { return 1; }
    };
    int main(int argc, char **argv) {
      return 0;
    }
""")


def test_c_chunks_ignore_braces_in_strings_and_comments():
    got = spans(kchunks.chunk_file("x.cpp", C_SRC))
    functions = [g for g in got if g[0] == "function"]
    assert functions == [("function", "first", 4, 8), ("function", "Node", 11, 13), ("function", "value", 14, 14),
                         ("function", "main", 16, 18)]
    assert not [g for g in got if g[1] == "ghost"]
    covered = sorted(n for _k, _s, a, b in got for n in range(a, b + 1))
    assert covered == list(range(1, 19))  # every line is in exactly one chunk


def test_other_text_is_60_line_windows_and_binary_is_skipped(tmp_path):
    text = "".join(f"line {n}\n" for n in range(1, 131))
    assert spans(kchunks.chunk_file("notes.txt", text)) == [
        ("window", None, 1, 60), ("window", None, 61, 120), ("window", None, 121, 130)]
    (tmp_path / "notes.txt").write_text(text)
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00binary")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    chunks = kchunks.chunk_repo(tmp_path, "demo")
    assert {c["path"] for c in chunks} == {"notes.txt"}
    assert all(c["repo"] == "demo" for c in chunks)


def test_python_that_does_not_parse_falls_back_to_windows():
    assert spans(kchunks.chunk_file("bad.py", "def x(:\n  pass\n")) == [("window", None, 1, 2)]


# ---------------------------------------------------------------- ranking


def chunk(path, start, end, text, symbol=None, kind="function"):
    return {"repo": "r", "path": path, "line_start": start, "line_end": end, "kind": kind, "symbol": symbol,
            "text": text}


def fact(key, value, path, start, end, cls="declared", note=None):
    out = {"key": key, "value": value, "class": cls,
           "source": {"repo": "r", "commit": C1, "path": path, "line_start": start, "line_end": end,
                      "method": "regex"}}
    return {**out, "note": note} if note else out


def doc(chunks, facts):
    return {"schema": "hive.knowledge-index.v1", "robot_id": "rover_a", "built_at": "2026-11-18T00:00:00Z",
            "repos": [{"name": "r", "url": "https://example.invalid/r", "commit": C1, "role": "car"}],
            "facts": facts, "chunks": chunks, "gaps": []}


CHUNKS = [
    chunk("fw/fw.ino", 1, 9, "void loop() {\n  if (Serial.available()) { apply(); }\n}", "loop"),
    chunk("fw/helpers.cpp", 1, 5, "void initPins() {\n  pinMode(A, OUTPUT);\n  Serial.begin(9600);\n}", "initPins"),
    chunk("drv/node.py", 1, 8, "def on_cmd(self, msg):\n    speed = msg.linear.x", "Node.on_cmd"),
    chunk("README.md", 1, 3, "A rover.", None, "window"),
]
FACTS = [
    fact("ino.fw.serial.baud", 9600, "fw/helpers.cpp", 3, 3),
    fact("ino.fw.loop.time_based_stop", False, "fw/fw.ino", 1, 9, "inferred",
         "absence: no millis() in loop(): no time-based stop"),
]


def test_a_chunk_is_found_through_the_facts_inside_it():
    query = "which baud rate"
    with_facts = ksearch.rank_chunks(doc(CHUNKS, FACTS), query, 3)
    assert [r["path"] for r in with_facts][:1] == ["fw/helpers.cpp"]
    assert ksearch.rank_chunks(doc(CHUNKS, []), query, 3) == []  # the word is only in the fact


def test_rank_chunks_result_shape_and_order():
    results = ksearch.rank_chunks(doc(CHUNKS, FACTS), "time based stop in the loop", 5)
    assert results[0]["path"] == "fw/fw.ino" and results[0]["lines"] == [1, 9]
    assert set(results[0]) >= {"repo", "path", "lines", "text", "score", "kind", "symbol"}
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True) and all(s > 0 for s in scores)


def test_rank_facts_only_positive_scores_and_empty_index():
    hits = ksearch.rank_facts(doc(CHUNKS, FACTS), "baud", 5)
    assert [h["key"] for h in hits] == ["ino.fw.serial.baud"] and hits[0]["score"] > 0
    assert ksearch.rank_facts(doc(CHUNKS, FACTS), "zebra", 5) == []
    assert ksearch.rank_facts(doc([], []), "baud", 5) == []
    assert ksearch.rank_chunks(doc([], []), "baud", 5) == []
    assert ksearch.rank_chunks(doc(CHUNKS, FACTS), "the of", 5) == []  # only stopwords: nothing matches


# ---------------------------------------------------------------- search over a stored index


def test_search_refuses_a_stale_index_then_serves_a_fresh_one(tmp_path):
    root, _source, commits = make_root(tmp_path, with_second_commit=True)
    kindex.write_index(root, kindex.build_index(root, "rover_a", "laptop"))
    set_fleet_commit(root, "rover_a", "rover-code", commits[1])
    with pytest.raises(KnowledgeError, match="stale"):
        ksearch.search(root, "rover_a", "serial baud", 3, "laptop")
    with pytest.raises(KnowledgeError, match="stale"):
        ksearch.search_facts(root, "rover_a", "serial baud", 3, "laptop")
    set_fleet_commit(root, "rover_a", "rover-code", commits[0])
    results = ksearch.search(root, "rover_a", "serial baud", 3, "laptop")
    assert results and results[0]["repo"] == "rover-code"
    facts = ksearch.search_facts(root, "rover_a", "serial baud", 3, "laptop")
    assert "serial.bridge.baud" in [f["key"] for f in facts]
