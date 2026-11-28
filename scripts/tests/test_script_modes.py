"""The scripts docs/ADD_A_ROBOT.md runs as commands (`scripts/<name>.sh ...`, not `bash scripts/...`) are executable in
the git index: an edit through the Windows UNC path drops the bit (A9 step 4 left fleet_up.sh 100644)."""
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "ADD_A_ROBOT.md"
COMMAND = re.compile(r"(?:^[ \t]*|&&\s*|;\s*)(scripts/[\w.-]+\.sh)\b", re.M)


def run_as_commands(text):
    """The scripts a guide runs directly: a `scripts/<name>.sh` at a line start or after && / ;."""
    return sorted(set(COMMAND.findall(text)))


def index_modes(paths):
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-s", "--", *paths], capture_output=True, text=True,
                         check=True, timeout=60).stdout
    return {line.split("\t", 1)[1]: line.split()[0] for line in out.splitlines()}


def test_run_as_commands_finds_direct_calls_only():
    text = "scripts/fleet_up.sh  # FLEET: UP\nscripts/fleet_down.sh && scripts/nav_up.sh x\nbash scripts/a.sh\n" \
           "see `scripts/pins.sh` for pins\n"
    assert run_as_commands(text) == ["scripts/fleet_down.sh", "scripts/fleet_up.sh", "scripts/nav_up.sh"]


def test_scripts_the_guide_runs_are_executable_in_the_index():
    scripts = run_as_commands(GUIDE.read_text(encoding="utf-8"))
    assert "scripts/fleet_up.sh" in scripts, "the guide no longer runs fleet_up.sh: re-anchor this test"
    modes = index_modes(scripts)
    assert set(modes) == set(scripts), f"not tracked: {sorted(set(scripts) - set(modes))}"
    assert {p: m for p, m in modes.items() if m != "100755"} == {}
