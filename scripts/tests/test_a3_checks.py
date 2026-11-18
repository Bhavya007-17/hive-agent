"""scripts/a3_checks.py: the A3 self-check's judges, each REJECTING a bad case before it approves a good one."""
import copy

import pytest
import yaml

import a3_checks

C = "a" * 40
EXPECTED = {"repo": "r", "commit": C, "facts": [
    {"key": "k.wheel", "value": 0.2032, "class": "declared", "path": "src/n.py", "lines": [32, 32], "method": "ast"},
    {"key": "k.stop", "value": False, "class": "inferred", "path": "fw/fw.ino", "lines": [42, 57], "method": "regex"},
]}


def index_of(expected):
    return {"facts": [{"key": e["key"], "value": e["value"], "class": e["class"],
                       "source": {"repo": "r", "commit": C, "path": e["path"], "line_start": e["lines"][0],
                                  "line_end": e["lines"][1], "method": e["method"]}} for e in expected["facts"]]}


def spoiled(change):
    doc = index_of(EXPECTED)
    change(doc["facts"])
    return doc


@pytest.mark.parametrize("change, expect", [
    (lambda f: f[0].update(value=0.25), "value"),
    (lambda f: f[1].update(value=0), "value"),  # a bool is not an int
    (lambda f: f[1].update(**{"class": "declared"}), "class"),
    (lambda f: f[0]["source"].update(line_start=31), "lines"),
    (lambda f: f[0]["source"].update(commit="b" * 40), "commit"),
    (lambda f: f.pop(0), "not extracted"),
])
def test_expected_judge_rejects_then_accepts(change, expect):
    lines, bad = a3_checks.judge_expected(spoiled(change), EXPECTED)
    assert bad == 1 and any(line.startswith("MISMATCH") and expect in line for line in lines)
    lines, bad = a3_checks.judge_expected(index_of(EXPECTED), EXPECTED)
    assert bad == 0 and lines[-1] == "EXPECTED FACTS: 2/2 exact"
    assert "ok  k.wheel = 0.2032  declared  r:src/n.py:32  ast" in lines


BODY = "    wheel_base_m:\n      value: 0.2032\n      evidence: {class: declared}\n    other_m:\n      value: 0.2032\n"


def test_set_value_refuses_absent_or_ambiguous_then_edits_one():
    with pytest.raises(ValueError, match="found 0"):
        a3_checks.set_value(BODY, "wheel_base_m", "0.5", "0.25")
    with pytest.raises(ValueError, match="found 2"):
        a3_checks.set_value(BODY + BODY, "wheel_base_m", "0.2032", "0.25")
    out = a3_checks.set_value(BODY, "wheel_base_m", "0.2032", "0.25")
    assert "wheel_base_m:\n      value: 0.25\n" in out and "other_m:\n      value: 0.2032" in out


def test_cli_set_value_bump_pin_require_and_usage(tmp_path, capsys):
    body = tmp_path / "b.yaml"
    body.write_text(BODY)
    assert a3_checks.main(["set-value", str(body), "wheel_base_m", "9", "1"]) == 1
    assert a3_checks.main(["set-value", str(body), "wheel_base_m", "0.2032", "0.25"]) == 0
    fleet = {"robots": [{"id": "rover_a", "repos": [{"name": "code", "commit": C}]}, {"id": "cam_b", "repos": []}]}
    for profile in ("laptop", "desktop"):
        (tmp_path / f"fleet.{profile}.yaml").write_text(yaml.safe_dump(copy.deepcopy(fleet)))
    assert a3_checks.main(["bump-pin", str(tmp_path), "absent", "b" * 40]) == 1
    assert a3_checks.main(["bump-pin", str(tmp_path), "code", "b" * 40]) == 0
    assert yaml.safe_load((tmp_path / "fleet.desktop.yaml").read_text())["robots"][0]["repos"][0]["commit"] == "b" * 40
    assert a3_checks.main(["require", str(body), "value: 0.25", "nowhere"]) == 1
    assert a3_checks.main(["require", str(body), "value: 0.25"]) == 0
    assert a3_checks.main([]) == 2
    index = tmp_path / "i.json"
    index.write_text(__import__("json").dumps(index_of(EXPECTED)))
    expected = tmp_path / "e.yaml"
    expected.write_text(yaml.safe_dump(EXPECTED))
    assert a3_checks.main(["expected", str(index), str(expected)]) == 0
    capsys.readouterr()
