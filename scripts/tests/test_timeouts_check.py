"""scripts/timeouts_check.py: the pinned catalog's timeout_s against the agent's worst-case elapsed bound (A9).

Bad case first: a catalog copy with map_area 60 s FAILs. The tmp trees copy the checkout's fleet files, robots/
and the laptop arena (with the time budget set per test); the catalogs are tiny SkillDef sources in the shape the
pinned catalog has (a class default, a timeout_s keyword per skill)."""
import re
import shutil
import tempfile
from pathlib import Path

import pytest

import timeouts_check as tc
from hive_agent.skills import base, pickplace, registry, seek

REPO = Path(__file__).resolve().parents[2]
PINNED = {"navigate_to": 240.0, "inspect_area": 60.0, "capture_image": 60.0, "scan_route": 60.0,
          "pick_object": 300.0, "place_object": 120.0, "map_area": 480.0}


def catalog_text(timeouts, default=60.0):
    calls = "\n".join(f'    SkillDef("{name}", "{name}()", 1.0, 1.0, "x"'
                      + ("" if value is None else f", timeout_s={value!r}") + "),"
                      for name, value in timeouts.items())
    return (f"class SkillDef(Strict):\n    name: str\n    timeout_s: float = {default!r}\n\n\n"
            f"SKILLS = [\n{calls}\n]\n")


def tree(tmp_path, budget=150):
    root = tmp_path / "repo"
    shutil.copytree(REPO / "robots", root / "robots")
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(REPO / name, root / name)
    text = (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8")
    text, n = re.subn(r"(\n    time_budget_s: )[0-9.]+", rf"\g<1>{budget}", text)
    assert n == 1
    (root / "arena").mkdir()
    (root / "arena" / "arena.laptop.yaml").write_text(text, encoding="utf-8")
    shutil.copy(REPO / "arena" / "policy.yaml", root / "arena" / "policy.yaml")   # B4: find_object's bound
    return root


def by_key(rows):
    return {(r.profile, r.robot, r.skill): r for r in rows}


def test_a_catalog_copy_with_map_area_60_s_fails(tmp_path, capsys):
    root = tree(tmp_path)
    catalog = tmp_path / "catalog.py"
    catalog.write_text(catalog_text({**PINNED, "map_area": 60.0}), encoding="utf-8")
    assert tc.main(["--root", str(root), "--profile", "laptop", "--catalog", str(catalog)]) == 1
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if " map_area " in ln)
    assert "FAIL" in line and "456.0" in line and "60.0" in line
    assert "timeouts_check: FAIL" in out


def test_map_area_fails_the_pinned_480_s_at_a_300_s_budget(tmp_path):
    rows = by_key(tc.check(tree(tmp_path, budget=300), ["laptop"], PINNED))
    row = rows[("laptop", "lidar_01", "map_area")]
    assert (row.verdict, row.bound_s, row.timeout_s) == ("FAIL", pytest.approx(606.0), 480.0)


@pytest.mark.parametrize("skill", ["pick_object", "place_object"])
def test_a_catalog_copy_with_a_pick_or_place_timeout_below_its_bound_fails(tmp_path, skill):
    root = tree(tmp_path)
    env = tc.env_of(root, "laptop", "gripper_01")
    bound = pickplace.elapsed_bound(env, env.view(), skill)
    row = by_key(tc.check(root, ["laptop"], {**PINNED, skill: bound - 1}))[("laptop", "gripper_01", skill)]
    assert (row.verdict, row.bound_s) == ("FAIL", pytest.approx(bound))
    row = by_key(tc.check(root, ["laptop"], {**PINNED, skill: bound}))[("laptop", "gripper_01", skill)]
    assert row.verdict == "PASS" and "every plan of one attempt" in row.note


def test_pick_and_place_fit_the_pinned_catalog(tmp_path):
    rows = by_key(tc.check(tree(tmp_path), ["laptop"], PINNED))
    for skill in ("pick_object", "place_object"):
        row = rows[("laptop", "gripper_01", skill)]
        assert row.verdict == "PASS" and row.bound_s <= PINNED[skill], row


def test_bad_a_served_skill_missing_from_the_catalog_fails(tmp_path):
    pinned = {k: v for k, v in PINNED.items() if k != "inspect_area"}
    row = by_key(tc.check(tree(tmp_path), ["laptop"], pinned))[("laptop", "camera_01", "inspect_area")]
    assert (row.verdict, row.note) == ("FAIL", "served, but not in the catalog")


def test_bad_an_agent_only_skill_that_cannot_run_is_not_checked(tmp_path):
    root = tree(tmp_path)
    path = root / "arena" / "arena.laptop.yaml"
    text = path.read_text(encoding="utf-8")
    start = text.index("  search_object:")
    path.write_text(text[:start] + text[text.index("  approach_object:", start):], encoding="utf-8")
    row = by_key(tc.check(root, ["laptop"], PINNED))[("laptop", "camera_01", "search_object")]
    assert row.verdict == "NOT CHECKED" and "perception.search_object" in row.note, row


def test_the_seek_skills_are_agent_only_rows_with_their_bound(tmp_path):
    root = tree(tmp_path)
    rows = by_key(tc.check(root, ["laptop"], PINNED))
    env = tc.env_of(root, "laptop", "camera_01")
    for skill in ("search_object", "approach_object"):
        row = rows[("laptop", "camera_01", skill)]
        assert (row.verdict, row.timeout_s) == ("NOT IN CATALOG", None) and "agent only" in row.note, row
        assert row.bound_s == pytest.approx(seek.elapsed_bound(env, env.view(), skill)) and row.bound_s > 0


def test_every_served_skill_passes_the_pinned_catalog_at_a_150_s_budget(tmp_path, capsys):
    root = tree(tmp_path)
    rows = tc.check(root, ["laptop"], PINNED)
    bad = [r for r in rows if r.verdict != "PASS" and not (r.verdict == "NOT IN CATALOG" and r.skill in tc.AGENT_ONLY)]
    assert rows and not bad, bad
    assert by_key(rows)[("laptop", "lidar_01", "map_area")].bound_s == pytest.approx(456.0)
    catalog = tmp_path / "catalog.py"
    catalog.write_text(catalog_text(PINNED), encoding="utf-8")
    assert tc.main(["--root", str(root), "--profile", "laptop", "--catalog", str(catalog)]) == 0
    out = capsys.readouterr().out
    assert "timeouts_check: PASS" in out and "4 of them agent only" in out   # A13's two, B4's two


def test_the_rows_are_the_bodies_served_skills_only(tmp_path):
    rows = tc.check(tree(tmp_path), ["laptop"], PINNED)
    served = {(r.robot, r.skill) for r in rows}
    assert ("lidar_01", "map_area") in served and ("camera_01", "capture_image") in served
    # navigate_to on the tracked localization (A10), pick/place on the verification source (A11)
    assert {s for r, s in served if r == "gripper_01"} == {"navigate_to", "pick_object", "place_object"}
    assert all(s in registry.SKILLS for _, s in served)


def test_a_camera_skill_is_bounded_on_a_stand_in_area_that_is_never_written(tmp_path):
    root = tree(tmp_path)
    arena = (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8")
    rows = by_key(tc.check(root, ["laptop"], PINNED))
    for skill in ("capture_image", "inspect_area"):
        row = rows[("laptop", "camera_01", skill)]
        assert row.verdict == "PASS" and "stand-in area" in row.note, row
    assert (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8") == arena
    assert not (root / "runs").exists()   # the stand-in epoch lived in a temporary runs dir


def test_a_run_skill_row_is_the_a4_formula(tmp_path):
    root = tree(tmp_path)
    rows = by_key(tc.check(root, ["laptop"], PINNED))
    env = tc.env_of(root, "laptop", "camera_01")
    with tempfile.TemporaryDirectory() as runs_dir:
        env, view = tc._stand_in_area(env, env.view(), Path(runs_dir))
        skill = registry.SKILLS["capture_image"]
        plan = skill.plan(base.Run(env, tc.PROBE_PARAMS["capture_image"], "bound", "bound", view, None, None),
                          "template", "bound")
    p = sum(s.args.get("timeout_ms", 0) for s in plan.steps) / 1000 + base.LOCAL_STEP_S
    expect = (skill.attempt_budget + 1) * p + skill.attempt_budget * (base.REREAD_WAIT_S + 30.0)
    assert rows[("laptop", "camera_01", "capture_image")].bound_s == pytest.approx(expect)


def test_navigate_to_is_bounded_on_a_stand_in_place_that_is_never_written(tmp_path):
    root = tree(tmp_path)
    before = (root / "arena" / "arena.laptop.yaml").read_bytes()
    row = by_key(tc.check(root, ["laptop"], PINNED))[("laptop", "lidar_01", "navigate_to")]
    assert row.verdict == "PASS" and "stand-in place" in row.note
    assert (root / "arena" / "arena.laptop.yaml").read_bytes() == before


def test_probe_params_are_the_skills_own_params():
    for name, params in tc.PROBE_PARAMS.items():
        assert registry.SKILLS[name].params_problem(params) is None, name
    assert set(tc.PROBE_PARAMS) | set(tc.OWN_BOUND) == set(registry.SKILLS)
    assert not set(tc.PROBE_PARAMS) & set(tc.OWN_BOUND) and set(tc.OWN_BOUND) == set(registry.RUNNERS)


def test_a_served_skill_missing_from_the_catalog_fails(tmp_path):
    timeouts = {k: v for k, v in PINNED.items() if k != "scan_route"}
    rows = [r for r in tc.check(tree(tmp_path), ["laptop"], timeouts) if r.skill == "scan_route"]
    assert rows and all(r.verdict == "FAIL" and "not in the catalog" in r.note for r in rows)


def test_a_profile_without_its_arena_is_not_checked(tmp_path, capsys):
    root = tree(tmp_path)
    rows = tc.check(root, ["desktop"], PINNED)
    assert [r.verdict for r in rows] == ["NOT CHECKED"] and "arena.desktop.yaml" in rows[0].note
    catalog = tmp_path / "catalog.py"
    catalog.write_text(catalog_text(PINNED), encoding="utf-8")
    assert tc.main(["--root", str(root), "--catalog", str(catalog)]) == 1  # both profiles by default
    assert "NOT CHECKED" in capsys.readouterr().out


@pytest.mark.parametrize("value, expect", [(240.0, 240.0), (60, 60.0), ("default 60.0", 60.0), (None, None),
                                           ("<BASE * 2>", None), ("default None", None)])
def test_catalog_timeout_values(value, expect):
    assert tc.seconds_of(value) == expect


def test_a_default_timeout_comes_from_the_class(tmp_path):
    catalog = tmp_path / "catalog.py"
    catalog.write_text(catalog_text({"capture_image": None, "map_area": 480.0}, default=45.0), encoding="utf-8")
    assert tc.catalog_timeouts(catalog.read_text(encoding="utf-8")) == {"capture_image": 45.0, "map_area": 480.0}


def test_an_unreadable_timeout_is_not_checked(tmp_path):
    rows = [r for r in tc.check(tree(tmp_path), ["laptop"], {**PINNED, "map_area": None}) if r.skill == "map_area"]
    assert [r.verdict for r in rows] == ["NOT CHECKED"]
