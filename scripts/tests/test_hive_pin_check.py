"""scripts/hive_pin_check.py: a self-check that starts the Executive or the bridge refuses an old pin and an unpatched
core (A9).

Bad cases first: a checkout off the pin, a tracked change, then a v1, unstamped, unreadable, unknown-patch or
other-Synapse core. The checkouts are tmp git repos with the pinned tree's bridge/patches names."""
import json
import subprocess

import pytest

import contract_diff as cd
import hive_pin_check as hp

SYN = "6f7b7840e2b3345f66412a0fb800f294cb94667c"
V1 = "corebrum-core-rosbridge-actions.v1.patch"
V2 = "corebrum-core-rosbridge-actions.v2.patch"


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def commit_all(repo, message):
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def hive(tmp_path):
    """(checkout, an older commit, HEAD)."""
    repo = tmp_path / "hive"
    (repo / "bridge" / "patches").mkdir(parents=True)
    for name in (V1, V2):
        (repo / "bridge" / "patches" / name).write_text("patch\n", encoding="utf-8")
    git(tmp_path, "init", "-q", str(repo))
    old = commit_all(repo, "old")
    (repo / "README").write_text("pinned\n", encoding="utf-8")
    return repo, old, commit_all(repo, "pinned")


def core(tmp_path, stamp="v2"):
    """A core dir whose package.json carries hive stamp (None: no package.json; "none": no hive key)."""
    directory = tmp_path / "core"
    directory.mkdir()
    if stamp is None:
        return directory
    pkg = {"name": "@corebrum/core"}
    if stamp == "v2":
        pkg["hive"] = {"synapse_commit": SYN, "patch": V2}
    elif stamp != "none":
        pkg["hive"] = stamp
    (directory / "package.json").write_text(json.dumps(pkg), encoding="utf-8")
    return directory


def test_a_checkout_off_the_pin_is_refused(hive):
    repo, old, head = hive
    problems = hp.checkout_problems(repo, old)
    assert len(problems) == 1 and head[:7] in problems[0] and old[:7] in problems[0]


def test_a_tracked_change_is_refused(hive):
    repo, _, head = hive
    (repo / "README").write_text("edited\n", encoding="utf-8")
    problems = hp.checkout_problems(repo, head)
    assert len(problems) == 1 and "README" in problems[0]


def test_a_missing_checkout_is_refused(tmp_path):
    assert "not a git checkout" in hp.checkout_problems(tmp_path / "nope", "0" * 40)[0]


def test_the_clean_pinned_checkout_passes(hive):
    repo, _, head = hive
    (repo / "untracked.log").write_text("x\n", encoding="utf-8")  # untracked files do not run
    assert hp.checkout_problems(repo, head) == []
    assert hp.checkout_problems(repo, head[:12]) == []  # a short pin names the same commit


@pytest.mark.parametrize("stamp, said", [
    ({"synapse_commit": SYN, "patch": V1}, "stamped \"" + V1),
    ("none", "no Hive patch stamp"),
    (None, "no readable package.json"),
    ({"synapse_commit": SYN, "patch": "corebrum-core-rosbridge-actions.v3.patch"}, "v3.patch"),
    ({"synapse_commit": "0" * 40, "patch": V2}, "synapse 0000000"),
    ({"patch": V2}, "synapse None"),
])
def test_a_core_that_is_not_the_v2_build_of_the_pinned_synapse_is_refused(hive, tmp_path, stamp, said):
    repo, _, _ = hive
    problems = hp.core_problems(core(tmp_path, stamp), repo, SYN)
    assert len(problems) == 1 and said in problems[0], problems


def test_a_corrupt_package_json_is_refused(hive, tmp_path):
    directory = core(tmp_path, None)
    (directory / "package.json").write_text("{not json", encoding="utf-8")
    assert "no Hive patch stamp" in hp.core_problems(directory, hive[0], SYN)[0]


def test_the_v2_core_of_the_pinned_synapse_passes(hive, tmp_path):
    assert hp.core_problems(core(tmp_path), hive[0], SYN) == []


def env_for(monkeypatch, repo, commit, core_dir):
    monkeypatch.setenv("HIVE", str(repo))
    monkeypatch.setenv("HIVE_COMMIT", commit)
    monkeypatch.setenv("SYNAPSE_COMMIT", SYN)
    monkeypatch.setenv("HIVE_CORE_DIR", str(core_dir))


def test_main_refuses_the_old_pin_then_passes_the_new_one(hive, tmp_path, monkeypatch, capsys):
    repo, old, head = hive
    env_for(monkeypatch, repo, old, core(tmp_path))
    assert hp.main([]) == 1
    out = capsys.readouterr().out
    assert "hive_pin_check: FAIL" in out and old[:7] in out
    monkeypatch.setenv("HIVE_COMMIT", head)
    assert hp.main([]) == 0
    out = capsys.readouterr().out
    assert "hive_pin_check: OK" in out and V2 in out and str(repo) in out


def test_main_refuses_a_v1_core(hive, tmp_path, monkeypatch, capsys):
    repo, _, head = hive
    env_for(monkeypatch, repo, head, core(tmp_path, {"synapse_commit": SYN, "patch": V1}))
    assert hp.main([]) == 1
    assert "hive_pin_check: FAIL" in capsys.readouterr().out


def test_no_core_checks_the_checkout_only(hive, tmp_path, monkeypatch, capsys):
    repo, old, head = hive
    env_for(monkeypatch, repo, head, tmp_path / "no_core")
    assert hp.main(["--no-core"]) == 0
    assert "core not checked" in capsys.readouterr().out
    monkeypatch.setenv("HIVE_COMMIT", old)
    assert hp.main(["--no-core"]) == 1


def test_the_core_dir_defaults_to_the_bridges(monkeypatch, tmp_path):
    monkeypatch.delenv("HIVE_CORE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert hp.core_dir() == tmp_path / ".hive-bridge" / "core"


def test_the_pins_are_pins_sh_defaults(monkeypatch):
    monkeypatch.delenv("SYNAPSE_COMMIT", raising=False)
    monkeypatch.delenv("HIVE_COMMIT", raising=False)
    text = cd.PINS.read_text(encoding="utf-8")
    assert f'SYNAPSE_COMMIT="${{SYNAPSE_COMMIT:-{cd.pin("SYNAPSE_COMMIT")}}}"' in text
    assert f'HIVE_COMMIT="${{HIVE_COMMIT:-{cd.pin("HIVE_COMMIT")}}}"' in text
    with pytest.raises(cd.SourceError, match="no NOT_A_PIN pin"):
        cd.pin("NOT_A_PIN")
