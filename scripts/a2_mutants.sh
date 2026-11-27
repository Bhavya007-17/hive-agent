#!/usr/bin/env bash
# Falsification of the A2 tests by mutation: a no-op mutant must pass them, and each anchored mutant of the body
# loader, the acceptance rules and the instance must make them fail. A mutant whose anchor is not found exactly once
# fails the gate (the code moved: update the anchor, never drop the mutant).
#
#   scripts/a2_mutants.sh [OUT_DIR]
#
# Each mutant is a copy of hive_agent/hive_agent with one text replacement, put first on PYTHONPATH; the tests are
# hive_agent/test/test_body*.py, test_core_*.py and test_instance_ros.py. Last line: A2 MUTANTS: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="${1:-$ROOT/runs/scratch/a2/mutants}"
rm -rf "$OUT"; mkdir -p "$OUT"
cd "$ROOT" || exit 2
set +u; source /opt/ros/jazzy/setup.bash; source "$HOME/hive_ws/install/setup.bash"; set -u
mapfile -t TESTS < <(ls hive_agent/test/test_body*.py hive_agent/test/test_core_*.py hive_agent/test/test_instance_ros.py)
B=hive_agent/hive_agent/body
C=hive_agent/hive_agent/core
failed=0

mutant() {  # name, file, old text, new text (empty old = no-op)
  local name="$1" file="$2" old="$3" new="$4" dir="$OUT/$1" rc line
  mkdir -p "$dir"; cp -r hive_agent/hive_agent "$dir/"
  if ! "$PY" - "$dir/hive_agent/${file#hive_agent/hive_agent/}" "$old" "$new" <<'PY'; then
import sys
path, old, new = sys.argv[1:]
text = open(path, encoding="utf-8").read()
if old and text.count(old) != 1:
    sys.exit(f"anchor found {text.count(old)} times")
open(path, "w", encoding="utf-8").write(text.replace(old, new) if old else text)
PY
    echo "FAIL  $name: anchor missing in $file"; failed=1; return
  fi
  PYTHONPATH="$dir:$ROOT/hive_agent/test:${PYTHONPATH:-}" "$PY" -m pytest -q -p no:cacheprovider -o pythonpath= \
    -o addopts= "${TESTS[@]}" >"$dir.log" 2>&1
  rc=$?; line="$(tail -n 1 "$dir.log")"
  if [ -z "$old" ]; then
    if [ $rc -eq 0 ]; then echo "ok    $name: tests pass  ($line)"; else echo "FAIL  $name: tests fail on the real code ($line)"; failed=1; fi
  elif [ $rc -ne 0 ] && ! grep -q "no tests ran\|ERROR collecting\|ImportError" "$dir.log"; then
    echo "ok    $name: KILLED  ($line)"
  else
    echo "FAIL  $name: SURVIVED or broke collection ($line)"; failed=1
  fi
}

echo "tests: ${TESTS[*]}"
mutant noop "$C/instance.py" "" ""
# item a, first line: a body citing a primitive without a binding fails to load
mutant body_no_binding_check "$B/loader.py" \
  'return schema.sanity_problems(values) + schema.binding_problems(merged)' 'return schema.sanity_problems(values)'
# item a, second line: a skill whose required evidence is unknown is rejected not_ready
mutant body_unknown_never_reported "$B/loader.py" \
  'return tuple(key for key in self.skills[skill] if key in self.facts and not self.facts[key].known)' 'return ()'
# _skill_rejection's rules: acceptance.readiness (the A9 fleet report) repeats them, so each of these anchors
# carries a line only _skill_rejection has
UNK=$'if unknown:\n        return Rejection("not_ready", f"{skill} needs evidence that is unknown: {\', \'.join(unknown)}")\n    pre = catalog.precheck('
mutant accept_ignores_unknown_evidence "$C/acceptance.py" "$UNK" "if False:${UNK#if unknown:}"
# item h (desktop rule, tested here on fixtures): a body that would need an emulated value fails to load
mutant body_desktop_takes_emulated "$B/loader.py" 'needed = [key for key in unknown if key in offered]' 'needed = []'
# the instance and the acceptance rules
mutant no_safety_stop "$C/instance.py" 'if reason is not None or outcome.status != "succeeded":' 'if False:'
mutant always_succeed "$C/instance.py" 'getattr(handle, call)()' 'handle.succeed()'
mutant no_busy "$C/acceptance.py" 'if run.active is not None:' 'if False:'
mutant no_stale_run "$C/acceptance.py" 'if env.run_id != run.run_id or goal.run_id != run.run_id:' 'if False:'
mutant no_duplicate "$C/acceptance.py" 'if env.attempt_id in run.seen:' 'if False:'
OVR=$'Rejection("bad_params", f"{skill}: {problem}")\n    if health.guard_mode == "override":'
mutant no_override "$C/acceptance.py" "$OVR" "${OVR%if health*}if False:"
HLT=$'return Rejection(*pre)\n    if health.problems:'
mutant no_health "$C/acceptance.py" "$HLT" "${HLT%if health*}if False:"
mutant reset_keeps_attempts "$C/runstate.py" 'self._seen.clear()' 'pass'
mutant rejection_not_stored "$C/runstate.py" 'self._rejections[attempt_id] = rejection.as_dict()' 'pass'
# the status dict goes on after battery_measured (the A9 capabilities key)
mutant battery_made_up "$C/instance.py" '"battery_measured": False,' '"battery_measured": False, "battery_pct": 0.0,'
mutant no_timeout "$C/instance.py" 'if time.monotonic() >= deadline:' 'if False:'
mutant no_accepted_first "$C/instance.py" 'self._feedback(handle, "accepted", 0.0)' 'pass'
echo "A2 MUTANTS: $([ $failed -eq 0 ] && echo PASS || echo FAIL)"
exit $failed
