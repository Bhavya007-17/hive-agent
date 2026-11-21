"""Facts contract, fleet repos, index build and load (Phase A3).

Falsification first: every contract rule has a fact that breaks it and is REJECTED; load_index REFUSES a missing,
malformed or stale index (a repo whose commit differs from the fleet file's pin) before a good one is served;
build_index REFUSES a cache whose HEAD is not the pin. Temp roots hold their own fleet files and git repos.
"""
import copy
import json
import re

import pytest

from hive_agent.knowledge import index as kindex
from hive_agent.knowledge.errors import KnowledgeError
from hive_agent.knowledge.facts import fact_problems, unique_keys

from test_knowledge_fixtures import make_root, read_json, repo_entry, set_fleet_commit, write_fleet

C1 = "a" * 40


def good_fact(**changes):
    base = {"key": "ros.n.sub.cmd.topic", "value": "cmd", "class": "declared",
            "source": {"repo": "r", "commit": C1, "path": "src/n.py", "line_start": 3, "line_end": 4,
                       "method": "ast"}}
    source = {**base["source"], **changes.pop("source", {})}
    return {**base, **changes, "source": source}


def without(fact, key):
    return {k: v for k, v in fact.items() if k != key}


# ---------------------------------------------------------------- the fact contract: rejections

BAD_FACTS = [
    pytest.param(good_fact(value=None), "value null", id="declared_null"),
    pytest.param(good_fact(**{"class": "unresolved"}, note="x"), "unresolved", id="unresolved_with_value"),
    pytest.param(good_fact(**{"class": "inferred"}), "note", id="inferred_without_note"),
    pytest.param(good_fact(value=None, **{"class": "unresolved"}), "note", id="unresolved_without_note"),
    pytest.param(good_fact(**{"class": "guessed"}), "class", id="unknown_class"),
    pytest.param(good_fact(source={"method": "llm"}), "method", id="unknown_method"),
    pytest.param(good_fact(source={"commit": "abc1234"}), "commit", id="short_commit"),
    pytest.param(good_fact(source={"line_start": 5}), "line_end", id="end_before_start"),
    pytest.param(good_fact(source={"line_start": 0}), "line_start", id="line_zero"),
    pytest.param(good_fact(source={"line_start": True}), "line_start", id="line_bool"),
    pytest.param(good_fact(source={"path": "/etc/passwd"}), "path", id="absolute_path"),
    pytest.param(good_fact(source={"path": "src/../../x"}), "path", id="dotdot_path"),
    pytest.param(good_fact(source={"path": "src\\n.py"}), "path", id="backslash_path"),
    pytest.param(good_fact(value={"a": 1}), "value", id="value_mapping"),
    pytest.param(good_fact(value=["a", 1]), "value", id="list_with_int"),
    pytest.param(good_fact(value=float("inf")), "finite", id="value_infinity"),
    pytest.param(good_fact(key=""), "key", id="empty_key"),
    pytest.param(good_fact(key="a b\nc"), "key", id="key_with_newline"),
    pytest.param(without(good_fact(), "source"), "source", id="missing_source"),
    pytest.param(good_fact(extra=1), "unknown key", id="unknown_key"),
    pytest.param(good_fact(note=""), "note", id="empty_note"),
    pytest.param("not a fact", "mapping", id="not_a_mapping"),
]


@pytest.mark.parametrize("fact, expect", BAD_FACTS)
def test_fact_contract_rejects(fact, expect):
    problems = fact_problems(fact)
    print(f"REJECTED: {problems}")
    assert problems and any(expect in p for p in problems), problems


def test_fact_contract_accepts_each_class_and_value_type():
    assert fact_problems(good_fact()) == []
    assert fact_problems(good_fact(value=None, **{"class": "unresolved"}, note="a variable")) == []
    assert fact_problems(good_fact(value=False, **{"class": "inferred"}, note="absence: x")) == []
    for value in (3, 0.5, True, ["a", "b"], [], "x"):
        assert fact_problems(good_fact(value=value)) == []


def test_unique_keys_suffixes_the_later_duplicates_and_returns_new_facts():
    facts = [good_fact(), good_fact(source={"line_start": 9, "line_end": 9}), good_fact(key="other")]
    before = copy.deepcopy(facts)
    out = unique_keys(facts)
    assert [f["key"] for f in out] == ["ros.n.sub.cmd.topic", "ros.n.sub.cmd.topic@9", "other"]
    assert facts == before


# ---------------------------------------------------------------- fleet_repos and the profile


def test_fleet_repos_refusals(tmp_path):
    write_fleet(tmp_path, [("rover_a", [repo_entry("code", C1)])])
    with pytest.raises(KnowledgeError, match="unknown robot"):
        kindex.fleet_repos(tmp_path, "laptop", "tank_07")
    with pytest.raises(KnowledgeError, match="fleet.prod.yaml|profile"):
        kindex.fleet_repos(tmp_path, "prod", "rover_a")
    with pytest.raises(KnowledgeError, match="cannot read"):
        kindex.fleet_repos(tmp_path / "absent", "laptop", "rover_a")
    for bad, expect in ((repo_entry("code", "abc"), "commit"), (repo_entry("../x", C1), "name"),
                        ({"name": "code", "commit": C1}, "url"), (repo_entry("code", C1, role="x"), "role")):
        write_fleet(tmp_path, [("rover_a", [bad])])
        with pytest.raises(KnowledgeError, match=expect):
            kindex.fleet_repos(tmp_path, "laptop", "rover_a")
    write_fleet(tmp_path, [("rover_a", "code")])
    with pytest.raises(KnowledgeError, match="list"):
        kindex.fleet_repos(tmp_path, "laptop", "rover_a")


def test_fleet_repos_returns_copies_and_empty_list(tmp_path):
    write_fleet(tmp_path, [("rover_a", [repo_entry("code", C1)]), ("cam_b", [])])
    repos = kindex.fleet_repos(tmp_path, "desktop", "rover_a")
    assert repos == [repo_entry("code", C1)]
    repos[0]["commit"] = "changed"
    assert kindex.fleet_repos(tmp_path, "desktop", "rover_a")[0]["commit"] == C1
    assert kindex.fleet_repos(tmp_path, "laptop", "cam_b") == []


def test_resolve_profile_never_guesses(tmp_path):
    with pytest.raises(KnowledgeError, match="HIVE_FLEET"):
        kindex.resolve_profile({}, tmp_path)
    with pytest.raises(KnowledgeError, match="prod"):
        kindex.resolve_profile({"HIVE_FLEET": "prod"}, tmp_path)
    (tmp_path / ".env").write_text("OTHER=1\nHIVE_FLEET=desktop\n")
    assert kindex.resolve_profile({}, tmp_path) == "desktop"
    assert kindex.resolve_profile({"HIVE_FLEET": "laptop"}, tmp_path) == "laptop"


@pytest.mark.parametrize("robot_id", ["../x", "Rover", "", "a/b"])
def test_index_path_refuses_a_bad_robot_id(tmp_path, robot_id):
    with pytest.raises(KnowledgeError, match="robot id"):
        kindex.index_path(tmp_path, robot_id)


# ---------------------------------------------------------------- build_index: refusals


def test_build_refuses_a_missing_cache(tmp_path):
    root, _source, commits = make_root(tmp_path)
    write_fleet(root, [("rover_a", [repo_entry("rover-code", commits[0]), repo_entry("absent", C1, "dependency")])])
    with pytest.raises(KnowledgeError, match="fetch"):
        kindex.build_index(root, "rover_a", "laptop")


def test_build_refuses_a_cache_head_that_is_not_the_pin(tmp_path):
    root, _source, commits = make_root(tmp_path, with_second_commit=True)
    set_fleet_commit(root, "rover_a", "rover-code", commits[1])
    with pytest.raises(KnowledgeError) as excinfo:
        kindex.build_index(root, "rover_a", "laptop")
    message = str(excinfo.value)
    print(f"REFUSED: {message}")
    assert commits[0] in message and commits[1] in message and "rover-code" in message


# ---------------------------------------------------------------- build / write / load


def test_build_robot_without_repos_is_an_empty_index_with_a_gap(tmp_path):
    root, _source, _commits = make_root(tmp_path)
    doc = kindex.build_index(root, "cam_b", "laptop")
    assert doc["repos"] == [] and doc["facts"] == [] and doc["chunks"] == []
    assert doc["gaps"] == ["no repo listed for this robot in fleet.laptop.yaml: empty index"]


def test_build_write_load_round_trip(tmp_path):
    root, _source, commits = make_root(tmp_path)
    doc = kindex.build_index(root, "rover_a", "laptop")
    assert doc["schema"] == "hive.knowledge-index.v1" and doc["robot_id"] == "rover_a"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", doc["built_at"])
    assert doc["repos"] == [repo_entry("rover-code", commits[0])]
    keys = {f["key"]: f for f in doc["facts"]}
    assert keys["ros.bridge.sub.cmd_vel.topic"]["source"]["commit"] == commits[0]
    assert keys["serial.bridge.baud"]["value"] == 57600
    assert keys["ino.fw.loop.time_based_stop"]["class"] == "inferred"
    assert {c["path"] for c in doc["chunks"]} >= {"README.md", "src/fw/fw.ino", "src/bridge_pkg/bridge_pkg/bridge.py"}
    assert all(set(c) == {"repo", "path", "line_start", "line_end", "kind", "symbol", "text"} for c in doc["chunks"])
    path = kindex.write_index(root, doc)
    assert path == root / "knowledge" / "index" / "rover_a.json"
    assert kindex.load_index(root, "rover_a", "laptop") == doc
    assert kindex.load_index(root, "rover_a", "desktop") == doc


# ---------------------------------------------------------------- load_index: refusals


@pytest.fixture
def built(tmp_path):
    root, source, commits = make_root(tmp_path, with_second_commit=True)
    kindex.write_index(root, kindex.build_index(root, "rover_a", "laptop"))
    return root, commits


def rewrite(root, change):
    path = kindex.index_path(root, "rover_a")
    path.write_text(json.dumps(change(read_json(path))), encoding="utf-8")


def test_fleet_repos_refuses_a_bad_path_and_build_refuses_a_missing_one(tmp_path):
    root, _source, commits = make_root(tmp_path)
    for bad in ("../x", "/abs", "a//b", "a/./b", "a/", "", 5, "a\\b"):
        write_fleet(root, [("rover_a", [{**repo_entry("rover-code", commits[0]), "path": bad}])])
        with pytest.raises(KnowledgeError, match="path"):
            kindex.fleet_repos(root, "laptop", "rover_a")
    write_fleet(root, [("rover_a", [{**repo_entry("rover-code", commits[0]), "path": "src/absent"}])])
    with pytest.raises(KnowledgeError, match="src/absent"):
        kindex.build_index(root, "rover_a", "laptop")


def test_build_with_a_repo_path_indexes_only_that_subtree_and_a_moved_path_is_stale(tmp_path):
    root, _source, commits = make_root(tmp_path)
    entry = {**repo_entry("rover-code", commits[0]), "path": "src/bridge_pkg"}
    write_fleet(root, [("rover_a", [entry]), ("cam_b", [])])
    doc = kindex.build_index(root, "rover_a", "laptop")
    assert doc["repos"] == [entry]
    assert doc["facts"] and all(f["source"]["path"].startswith("src/bridge_pkg/") for f in doc["facts"])
    assert doc["chunks"] and all(c["path"].startswith("src/bridge_pkg/") for c in doc["chunks"])
    kindex.write_index(root, doc)
    assert kindex.load_index(root, "rover_a", "laptop") == doc
    write_fleet(root, [("rover_a", [{**entry, "path": "src/fw"}]), ("cam_b", [])])
    with pytest.raises(KnowledgeError, match="stale.*path"):
        kindex.load_index(root, "rover_a", "laptop")


def test_load_refuses_a_missing_index(tmp_path):
    root, _source, _commits = make_root(tmp_path)
    with pytest.raises(KnowledgeError, match="no index"):
        kindex.load_index(root, "rover_a", "laptop")


def test_load_refuses_a_stale_index_naming_the_repo_and_both_commits(built):
    root, commits = built
    set_fleet_commit(root, "rover_a", "rover-code", commits[1])
    with pytest.raises(KnowledgeError) as excinfo:
        kindex.load_index(root, "rover_a", "laptop")
    message = str(excinfo.value)
    print(f"REFUSED: {message}")
    assert "stale" in message and "rover-code" in message and commits[0] in message and commits[1] in message


def test_load_refuses_when_the_fleet_adds_or_drops_a_repo(built):
    root, commits = built
    write_fleet(root, [("rover_a", [repo_entry("rover-code", commits[0]), repo_entry("extra", C1, "dependency")]),
                       ("cam_b", [])])
    with pytest.raises(KnowledgeError, match="stale.*extra"):
        kindex.load_index(root, "rover_a", "laptop")
    write_fleet(root, [("rover_a", []), ("cam_b", [])])
    with pytest.raises(KnowledgeError, match="stale.*rover-code"):
        kindex.load_index(root, "rover_a", "laptop")


MALFORMED = [
    pytest.param(lambda d: {**d, "schema": "hive.knowledge-index.v0"}, "schema", id="wrong_schema"),
    pytest.param(lambda d: {**d, "robot_id": "cam_b"}, "robot_id", id="other_robot"),
    pytest.param(lambda d: {k: v for k, v in d.items() if k != "facts"}, "facts", id="no_facts"),
    pytest.param(lambda d: {**d, "facts": [{**d["facts"][0], "value": None}] + d["facts"][1:]}, "value null",
                 id="declared_fact_null"),
    pytest.param(lambda d: {**d, "facts": [{**d["facts"][0], "source": {**d["facts"][0]["source"],
                                                                        "commit": "b" * 40}}]},
                 "commit", id="fact_from_another_commit"),
    pytest.param(lambda d: {**d, "facts": [{**d["facts"][0], "source": {**d["facts"][0]["source"],
                                                                        "repo": "other"}}]},
                 "repo", id="fact_from_unlisted_repo"),
    pytest.param(lambda d: {**d, "chunks": [{"path": "x"}]}, "chunk", id="chunk_missing_keys"),
    pytest.param(lambda d: {**d, "gaps": [1]}, "gaps", id="gap_not_string"),
    pytest.param(lambda d: {**d, "repos": [{"name": "rover-code"}]}, "repos", id="repo_without_commit"),
]


@pytest.mark.parametrize("change, expect", MALFORMED)
def test_load_refuses_a_malformed_index(built, change, expect):
    root, _commits = built
    rewrite(root, change)
    with pytest.raises(KnowledgeError, match=expect):
        kindex.load_index(root, "rover_a", "laptop")


def test_load_refuses_text_that_is_not_json(built):
    root, _commits = built
    kindex.index_path(root, "rover_a").write_text("{not json", encoding="utf-8")
    with pytest.raises(KnowledgeError, match="JSON"):
        kindex.load_index(root, "rover_a", "laptop")
