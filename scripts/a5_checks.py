#!/usr/bin/env python3
"""The judges of the Phase A5 laptop self-check (scripts/a5_selfcheck.sh). Each reads evidence and prints PASS or
FAIL with the reason; the self-check shows every judge refusing a deliberately bad case before a real one.

    a5_checks.py paths [FILE]                     the changed paths (one per line, stdin or FILE) stay in the
                                                  phase's directories: robots/, fleet.*.yaml, agenticros/configs/,
                                                  arena/, knowledge/, docs/, scripts/, plus DECISIONS.md and
                                                  KNOWN_FLAKES.md (never hive_agent/hive_agent)
    a5_checks.py describe FILE ROBOT              a /<robot>/agent/describe JSON: that robot, no health problem,
                                                  declared facts, every skill with no unknown requirement
    a5_checks.py check-real FILE                  check_real.mjs output: 8/8 checks passed, no FAIL line
    a5_checks.py outcome FILE KEY=VALUE...        a scripts/skill_goal.py outcome JSON, labelled SIM: each KEY
                                                  (dotted path, e.g. result.status) holds VALUE
    a5_checks.py mutants ROOT ROBOT               body_lint REJECTS each deliberately wrong copy of
                                                  robots/<ROBOT>.yaml (in a temp copy of ROOT), then passes the
                                                  real one
Exit status: 0 PASS, 1 FAIL, 2 usage.
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ALLOWED = (re.compile(r"robots/.+"), re.compile(r"fleet\.[a-z]+\.yaml"), re.compile(r"agenticros/configs/.+"),
           re.compile(r"arena/.+"), re.compile(r"knowledge/.+"), re.compile(r"docs/.+"), re.compile(r"scripts/.+"),
           # the two logs the phase and the preamble order written (step 1: "Log the launch you used in
           # DECISIONS.md"; rule 11: flaky results go in KNOWN_FLAKES.md); both live at the repo root
           re.compile(r"DECISIONS\.md"), re.compile(r"KNOWN_FLAKES\.md"))
CORE = "hive_agent/hive_agent/"


def path_problems(paths):
    """Changed paths outside the phase's directories (a core path is named as such)."""
    out = []
    for path in paths:
        if path.startswith(CORE):
            out.append(f"{path}: core code (hive_agent/hive_agent) changed")
        elif not any(rule.fullmatch(path) for rule in ALLOWED):
            out.append(f"{path}: outside robots/, fleet.*.yaml, agenticros/configs/, arena/, knowledge/, docs/, scripts/")
    return out


def describe_problems(doc, robot):
    if not isinstance(doc, dict):
        return ["the describe reply is not a JSON object"]
    out = [] if doc.get("robot_id") == robot else [f"robot_id is {doc.get('robot_id')!r}, not {robot!r}"]
    problems = (doc.get("health") or {}).get("problems")
    out += [] if problems == [] else [f"health problems: {problems!r}"]
    body = doc.get("body") or {}
    if not (body.get("evidence") or {}).get("declared"):
        out.append("no declared fact in the body")
    skills = body.get("skills") or {}
    out += [] if skills else ["no skill declared"]
    out += [f"skill {name} has unknown requirements {s.get('unknown')!r}" for name, s in sorted(skills.items())
            if s.get("unknown") != []]
    return out


def check_real_problems(text):
    lines = text.splitlines()
    out = [f"failed check: {line.strip()}" for line in lines if line.startswith("FAIL")]
    last = next((line for line in reversed(lines) if "checks passed" in line), None)
    if last is None or not last.startswith("8/8 checks passed"):
        out.append(f"the summary is {last!r}, not 8/8 checks passed")
    return out


def _dig(doc, dotted):
    value = doc
    for part in dotted.split("."):
        if isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        elif isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return None
    return value


def outcome_problems(doc, expectations):
    if not isinstance(doc, dict):
        return ["the outcome is not a JSON object"]
    out = [] if str(doc.get("label", "")).startswith("SIM ") else [f"label {doc.get('label')!r} is not SIM"]
    for key, want in expectations:
        got = _dig(doc, key)
        if str(got) != want:
            out.append(f"{key} is {got!r}, expected {want!r}")
    return out


# ------------------------------------------------------------------------------------------- body mutants


MUTANTS = (
    ("a value the code does not hold (wheel_separation 0.36 at model.sdf:210)", "value: 0.36\n", "value: 0.35\n"),
    ("a citation of the gz-side line (amr_bridge.yaml:20 names /model/synapse_amr/cmd_vel, not /cmd_vel)",
     'config/amr_bridge.yaml:19"', 'config/amr_bridge.yaml:20"'),
    ("an image width the model does not declare (model.sdf:57 holds 640)", "value: 640\n", "value: 1280\n"),
)


def _lint(root, robot):
    result = subprocess.run([sys.executable, str(Path(root) / "scripts" / "body_lint.py"), "--root", str(root),
                             robot], capture_output=True, text=True, timeout=300)
    lines = [line for line in result.stdout.splitlines() if not line.startswith("GAP")]
    return result.returncode, lines


def mutants(root, robot, say=print):
    """Problems: a mutant body_lint passed, or the real body failed."""
    root = Path(root)
    problems = []
    real = (root / "robots" / f"{robot}.yaml").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "root"
        copy.mkdir()
        for name in ("robots", "scripts", "arena", "agenticros"):
            shutil.copytree(root / name, copy / name, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("fleet.laptop.yaml", "fleet.desktop.yaml", ".env"):
            if (root / name).exists():
                shutil.copy2(root / name, copy / name)
        (copy / "knowledge").mkdir()
        shutil.copytree(root / "knowledge" / "index", copy / "knowledge" / "index")
        (copy / "knowledge" / "cache").symlink_to(root / "knowledge" / "cache")
        (copy / "hive_agent").symlink_to(root / "hive_agent")
        for why, old, new in MUTANTS:
            if real.count(old) < 1:
                problems.append(f"mutant not applicable ({why}): {old!r} not in the body")
                continue
            (copy / "robots" / f"{robot}.yaml").write_text(real.replace(old, new, 1), encoding="utf-8")
            code, lines = _lint(copy, robot)
            verdict = "REJECTED" if code != 0 else "ACCEPTED"
            say(f"mutant {verdict}: {why}: {' | '.join(line for line in lines if line.startswith(('FAIL', 'BODY')))}")
            if code == 0:
                problems.append(f"body_lint accepted a wrong body: {why}")
        (copy / "robots" / f"{robot}.yaml").write_text(real, encoding="utf-8")
        code, lines = _lint(copy, robot)
        say(f"real body: {' | '.join(lines[-2:])}")
        if code != 0:
            problems.append("body_lint failed the real body")
    return problems


# ------------------------------------------------------------------------------------------------ CLI


def _read(path):
    return sys.stdin.read() if path in (None, "-") else Path(path).read_text(encoding="utf-8")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    command, rest = argv[0], argv[1:]
    try:
        if command == "paths" and len(rest) <= 1:
            paths = [line.strip() for line in _read(rest[0] if rest else None).splitlines() if line.strip()]
            problems = path_problems(paths) + ([] if paths else ["no changed path given"])
        elif command == "describe" and len(rest) == 2:
            problems = describe_problems(json.loads(_read(rest[0])), rest[1])
        elif command == "check-real" and len(rest) == 1:
            problems = check_real_problems(_read(rest[0]))
        elif command == "outcome" and len(rest) >= 2 and all("=" in r for r in rest[1:]):
            problems = outcome_problems(json.loads(_read(rest[0])), [tuple(r.split("=", 1)) for r in rest[1:]])
        elif command == "mutants" and len(rest) == 2:
            problems = mutants(rest[0], rest[1])
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except (OSError, ValueError) as exc:
        problems = [f"cannot read the evidence: {exc}"]
    for problem in problems:
        print(f"  - {problem}")
    print(f"{command}: {'PASS' if not problems else 'FAIL'}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
