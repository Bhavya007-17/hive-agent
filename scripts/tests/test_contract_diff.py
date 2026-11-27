"""scripts/contract_diff.py: the frozen contracts between two Hive trees, and every other change with its verdict.

Each check is shown failing on a deliberately broken copy before a clean pair passes (falsification first). The
fixtures are tiny Hive trees in tmp_path: the two ROS interface files, contracts.py, catalog.py, the fake world,
the bridge's reset call and a DECISIONS.md holding the verdict lines.
"""
import subprocess
import textwrap

import pytest

import contract_diff as cd

ACTION = "# goal\nstring envelope_json\n---\n# result\nstring result_json\nstring observations_json\n---\n# feedback\n"
SRV = "string command\nstring args_json\n---\nbool ok\nstring message\nstring data_json\n"

CONTRACTS = '''\
from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

TASK_ENVELOPE_SCHEMA = "hive.task-envelope.v1"
TASK_EVENT_SCHEMA = "hive.task-event.v1"
SkillKind = Literal["navigate_to", "inspect_area", "capture_image", "scan_route", "pick_object", "place_object"]
ObjectLabel = Literal["red_block", "blue_block"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class TaskEnvelope(Strict):
    schema_version: Literal["hive.task-envelope.v1"] = TASK_ENVELOPE_SCHEMA
    run_id: str
    skill: SkillKind
    params: dict[str, Any]
    timeout_s: float = Field(gt=0, le=600)


TaskStatus = Literal["accepted", "rejected", "running", "succeeded", "failed", "canceled", "uncertain"]
TERMINAL_STATUSES = {"rejected", "succeeded", "failed", "canceled", "uncertain"}


class TaskError(Strict):
    code: str
    message: str


class TaskEvent(Strict):
    schema_version: Literal["hive.task-event.v1"] = TASK_EVENT_SCHEMA
    status: TaskStatus
    result: Optional[dict[str, Any]] = None
'''

CATALOG = '''\
class SkillDef:
    pass


SKILLS = {s.name: s for s in [
    SkillDef("navigate_to", "navigate_to(location_id)", 4.0, 3.0, "arrival", timeout_s=240.0),
    SkillDef("inspect_area", "inspect_area(area_id, label)", 1.0, 1.0, "seen"),
]}
'''

FAKE_WORLD = '''\
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Outcome:
    status: str
    result: dict[str, Any] = field(default_factory=dict)
    error: Optional[dict[str, str]] = None
    observations: list[dict[str, Any]] = field(default_factory=list)
    energy_used_pct: float = 0.0


class FakeWorld:
    def execute(self, skill, params):
        if skill == "navigate_to":
            if params.get("blocked"):
                return Outcome("failed", {"location_id": "x"}, {"code": "route_blocked"},
                               [{"kind": "route_blocked", "entity_id": "r", "route_id": "r"}])
            return Outcome("succeeded", {"location_id": "x"}, energy_used_pct=1.0)
        if skill == "inspect_area":
            if params.get("absent"):
                obs = {"kind": "object_absent", "entity_id": "e", "area_id": "a", "label": "l"}
            else:
                obs = {"kind": "object_seen", "entity_id": "e", "area_id": "a", "label": "l", "attrs": {}}
            return Outcome("succeeded", {"found": []}, observations=[obs])
        if skill == "capture_image":
            return Outcome("succeeded", {"image_ref": "i"}, None, [{"kind": "image", "entity_id": "i"}])
        if skill == "scan_route":
            kind = "route_blocked" if params.get("b") else "route_clear"
            return Outcome("succeeded", {"route_id": "r", "status": "s"}, None,
                           [{"kind": kind, "entity_id": "r", "route_id": "r"}])
        if skill == "pick_object":
            return Outcome("succeeded", {"object_id": "o", "held": True, "location_id": "x"})
        if skill == "place_object":
            result = {"object_id": "o"}
            result["released"] = True
            return Outcome("succeeded", result)
        raise ValueError(skill)
'''

SERVER = 'const r = await control("reset", { run_id: msg.run_id, faults: msg.faults || [] });\n'

DECISIONS = "# Decisions\n"


def write_tree(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def base_files():
    return {cd.ACTION_FILE: ACTION, cd.SRV_FILE: SRV, cd.CONTRACTS: CONTRACTS, cd.CATALOG: CATALOG,
            cd.FAKE_WORLD: FAKE_WORLD, cd.SERVER: SERVER}


@pytest.fixture
def pair(tmp_path):
    """(old, new, decisions) with new an exact copy of old; tests edit new_files before building."""
    def build(new_edits=None, decisions=DECISIONS):
        old = write_tree(tmp_path / "old", base_files())
        files = base_files()
        files.update(new_edits or {})
        new = write_tree(tmp_path / "new", {k: v for k, v in files.items() if v is not None})
        return cd.Source(str(old)), cd.Source(str(new)), decisions
    return build


def run(old, new, decisions):
    report = cd.compare(old, new, decisions)
    return report.ok, "\n".join(report.lines)


def verdicts(*ids):
    return DECISIONS + "".join(f"- 2026-11-25 A9: contract {i}: verdict for {i}.\n" for i in ids)


# --- frozen bytes ---------------------------------------------------------------------------------------------

def test_identical_trees_pass(pair):
    ok, out = run(*pair())
    assert ok, out
    assert "FROZEN  ros/hive_interfaces/action/ExecuteSkill.action identical" in out
    assert "CONTRACT_DIFF: PASS" in out


def test_action_one_byte_changed_fails(pair):
    ok, out = run(*pair({cd.ACTION_FILE: ACTION + " "}))
    assert not ok
    assert "FAIL  ros/hive_interfaces/action/ExecuteSkill.action differs" in out


def test_srv_missing_fails(pair):
    ok, out = run(*pair({cd.SRV_FILE: None}))
    assert not ok
    assert "FleetControl.srv missing" in out


# --- envelope ---------------------------------------------------------------------------------------------------

def test_envelope_field_type_change_fails(pair):
    ok, out = run(*pair({cd.CONTRACTS: CONTRACTS.replace("timeout_s: float = Field(gt=0, le=600)",
                                                          "timeout_s: float = Field(gt=0, le=900)")}))
    assert not ok
    assert "FAIL  TaskEnvelope changed" in out
    assert "le=900" in out


def test_task_event_change_fails(pair):
    ok, out = run(*pair({cd.CONTRACTS: CONTRACTS.replace("    status: TaskStatus\n", "    state: TaskStatus\n")}))
    assert not ok
    assert "FAIL  TaskEvent changed" in out


def test_skillkind_plus_map_area_passes_with_verdict(pair):
    new = CONTRACTS.replace('"place_object"]', '"place_object", "map_area"]')
    ok, out = run(*pair({cd.CONTRACTS: new}, decisions=verdicts("map_area")))
    assert ok, out
    assert "ENVELOPE SkillKind += map_area" in out


def test_skillkind_other_addition_fails(pair):
    new = CONTRACTS.replace('"place_object"]', '"place_object", "fly_to"]')
    ok, out = run(*pair({cd.CONTRACTS: new}, decisions=verdicts("map_area")))
    assert not ok
    assert "FAIL  SkillKind added ['fly_to']" in out


def test_skillkind_removal_fails(pair):
    new = CONTRACTS.replace(', "place_object"]', ', "map_area"]')
    ok, out = run(*pair({cd.CONTRACTS: new}, decisions=verdicts("map_area")))
    assert not ok
    assert "FAIL  SkillKind removed ['place_object']" in out


# --- outcomes of the six original skills ------------------------------------------------------------------------

def test_signatures_resolve_names_ifexp_and_subscripts():
    sigs = cd.outcome_signatures(FAKE_WORLD)
    assert set(sigs) == set(cd.ORIGINAL_SKILLS)
    inspect = sigs["inspect_area"]
    assert inspect == {("succeeded", frozenset({"found"}),
                        frozenset({("object_absent", frozenset({"kind", "entity_id", "area_id", "label"})),
                                   ("object_seen", frozenset({"kind", "entity_id", "area_id", "label", "attrs"}))}))}
    (scan,) = sigs["scan_route"]
    assert {kind for kind, _ in scan[2]} == {"route_blocked|route_clear"}
    (place,) = sigs["place_object"]
    assert place[1] == frozenset({"object_id", "released"})


def test_renamed_result_key_fails(pair):
    ok, out = run(*pair({cd.FAKE_WORLD: FAKE_WORLD.replace('{"found": []}', '{"found_ids": []}')}))
    assert not ok
    assert "FAIL  inspect_area outcomes differ" in out
    assert "found_ids" in out


def test_renamed_observation_key_fails(pair):
    ok, out = run(*pair({cd.FAKE_WORLD: FAKE_WORLD.replace('"route_id": "r"}])\n        if skill == "pick',
                                                             '"route": "r"}])\n        if skill == "pick')}))
    assert not ok
    assert "FAIL  scan_route outcomes differ" in out


def test_subscript_added_key_counts(pair):
    ok, out = run(*pair({cd.FAKE_WORLD: FAKE_WORLD.replace('result["released"] = True',
                                                             'result["released"] = True\n            result["x"] = 1')}))
    assert not ok
    assert "FAIL  place_object outcomes differ" in out


def test_branch_moved_to_helper_fails(pair):
    moved = FAKE_WORLD.replace('return Outcome("succeeded", {"object_id": "o", "held": True, "location_id": "x"})',
                               'return self._pick(params)')
    ok, out = run(*pair({cd.FAKE_WORLD: moved}))
    assert not ok
    assert "FAIL  pick_object: no Outcome(...) in the new fake world" in out


def test_new_skill_branch_is_listed_not_compared(pair):
    extra = FAKE_WORLD.replace("        raise ValueError(skill)",
                               '        if skill == "map_area":\n'
                               '            return Outcome("succeeded", {"area_id": "arena", "coverage": 1.0})\n'
                               "        raise ValueError(skill)")
    ok, out = run(*pair({cd.FAKE_WORLD: extra}, decisions=verdicts("map_area")))
    assert ok, out
    assert "map_area" in out and "area_id" in out


# --- other changes: claimed, evidenced, verdict from DECISIONS.md -----------------------------------------------

def test_unreviewed_contract_name_fails(pair):
    ok, out = run(*pair({cd.CONTRACTS: CONTRACTS + "\n\nclass Teleport(Strict):\n    to: str\n"}))
    assert not ok
    assert "FAIL  unreviewed change in backend/hive_exec/contracts.py: Teleport (added)" in out


def test_claimed_change_without_decisions_line_fails(pair):
    new = CONTRACTS.replace('ObjectLabel = Literal["red_block", "blue_block"]',
                            'ObjectLabel = Annotated[str, Field(pattern=LABEL_PATTERN)]')
    ok, out = run(*pair({cd.CONTRACTS: new}))
    assert not ok
    assert "FAIL  object_label: no DECISIONS.md line 'A9: contract object_label:'" in out


def test_claimed_change_with_decisions_line_passes_and_prints_it(pair):
    new = CONTRACTS.replace('ObjectLabel = Literal["red_block", "blue_block"]',
                            'ObjectLabel = Annotated[str, Field(pattern=LABEL_PATTERN)]')
    ok, out = run(*pair({cd.CONTRACTS: new}, decisions=verdicts("object_label")))
    assert ok, out
    assert "CHANGE object_label" in out
    assert "ObjectLabel (changed)" in out
    assert "DECISIONS: verdict for object_label." in out


def test_reset_args_change_is_an_item(pair):
    new = SERVER.replace("faults: msg.faults || [] }", 'faults: msg.faults || [], world: msg.world ?? "fixed" }')
    ok, out = run(*pair({cd.SERVER: new}))
    assert not ok
    assert "reset_world_seed" in out
    ok, out = run(*pair({cd.SERVER: new}, decisions=verdicts("reset_world_seed")))
    assert ok, out
    assert 'world: msg.world ?? "fixed"' in out


def test_timeouts_table(pair):
    new = CATALOG.replace('"seen")', '"seen", timeout_s=60.0)')
    ok, out = run(*pair({cd.CATALOG: new}, decisions=verdicts("timeouts")))
    assert ok, out
    assert "inspect_area: None -> 60.0" in out
    assert "navigate_to: 240.0 -> 240.0" in out


def test_fleet_report_file_added_is_an_item(pair):
    ok, out = run(*pair({cd.FLEET_REPORT: 'FLEET_SCHEMA = "hive.fleet-report.v1"\n'}))
    assert not ok
    assert "fleet_report" in out
    ok, out = run(*pair({cd.FLEET_REPORT: 'FLEET_SCHEMA = "hive.fleet-report.v1"\n'},
                        decisions=verdicts("fleet_report")))
    assert ok, out


def test_envelope_schema_must_match_parsed_envelope(pair):
    good = ('{"properties": {"schema_version": {}, "run_id": {}, "skill": {"enum": ["navigate_to", "inspect_area", '
            '"capture_image", "scan_route", "pick_object", "place_object"]}, "params": {}, "timeout_s": {}}}')
    ok, out = run(*pair({cd.ENVELOPE_SCHEMA: good}, decisions=verdicts("envelope_schema")))
    assert ok, out
    bad = good.replace('"run_id": {}, ', "")
    ok, out = run(*pair({cd.ENVELOPE_SCHEMA: bad}, decisions=verdicts("envelope_schema")))
    assert not ok
    assert "FAIL  envelope_schema: properties" in out


# --- sources ------------------------------------------------------------------------------------------------------

def test_git_rev_source(tmp_path):
    repo = tmp_path / "repo"
    write_tree(repo, {cd.ACTION_FILE: ACTION})
    git = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["add", cd.ACTION_FILE], check=True)
    subprocess.run(git + ["commit", "-qm", "x"], check=True)
    src = cd.Source("HEAD", repo=str(repo))
    assert src.read(cd.ACTION_FILE) == ACTION
    assert src.read(cd.SRV_FILE) is None
    with pytest.raises(cd.SourceError):
        cd.Source("no_such_rev", repo=str(repo))


def test_main_exit_codes(tmp_path, capsys):
    old = write_tree(tmp_path / "old", base_files())
    files = base_files()
    files[cd.FAKE_WORLD] = FAKE_WORLD.replace('"held": True', '"holding": True')
    new = write_tree(tmp_path / "new", files)
    dec = tmp_path / "DECISIONS.md"
    dec.write_text(DECISIONS)
    assert cd.main([str(old), str(old), "--decisions", str(dec)]) == 0
    assert cd.main([str(old), str(new), "--decisions", str(dec)]) == 1
    assert "CONTRACT_DIFF: FAIL" in capsys.readouterr().out
    assert cd.main([str(tmp_path / "nope"), str(new), "--decisions", str(dec), "--repo", str(tmp_path)]) == 2


def test_pinned_source_is_the_pins_sh_commit(tmp_path, monkeypatch):
    monkeypatch.delenv("HIVE_COMMIT", raising=False)
    pins = tmp_path / "pins.sh"
    pins.write_text('HIVE_WS="${HIVE_WS:-$HOME/hive_ws}"\n', encoding="utf-8")
    monkeypatch.setattr(cd, "PINS", pins)
    with pytest.raises(cd.SourceError, match="no HIVE_COMMIT pin"):
        cd.pinned_source(repo=str(tmp_path))
    repo = tmp_path / "hive"
    git = ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t"]
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "f").write_text("x", encoding="utf-8")
    subprocess.run(git + ["add", "f"], check=True)
    subprocess.run(git + ["commit", "-qm", "x"], check=True)
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    pins.write_text(f'HIVE_COMMIT="${{HIVE_COMMIT:-{sha}}}"\n', encoding="utf-8")
    monkeypatch.setenv("HIVE", str(repo))
    src = cd.pinned_source()
    assert src.commit == sha and src.read("f") == "x"
    monkeypatch.setenv("HIVE_COMMIT", "no_such_rev")
    with pytest.raises(cd.SourceError, match="no_such_rev"):
        cd.pinned_source()


def test_set_values():
    assert cd.set_values("A = {'x', 'y'}\nB = ('z',)\n", "A") == ["x", "y"]
    assert cd.set_values("A = {'x', 'y'}\nB = ('z',)\n", "B") == ["z"]
    assert cd.set_values("A = frozenset()\n", "A") is None and cd.set_values("", "A") is None
