#!/usr/bin/env bash
# Floor falsification gate (phase A1): the cmd guard's per-wheel floor tests must FAIL against a copy of the guard
# core whose floor step is disabled, and PASS against the real code.
#
#   scripts/guard_floor_falsify.sh
#
# The copy of hive_car_stack/hive_car_stack lives in a temp dir that is removed on exit; the real tree is never
# changed. In the copy the body of lift_wheel() (the floor step, a function of its own) is replaced by the identity;
# when that anchor is not found exactly once the gate fails. The floor tests are the tests named test_floor_* in
# hive_car_stack/test/test_guard_core.py, selected with -k floor; the mutant is first on PYTHONPATH and pytest's
# own pythonpath setting is emptied for that run, so the real package cannot shadow it.
#
# Tests of this gate only (printed loudly when set): HIVE_FLOOR_ANCHOR (default lift_wheel) names the function to
# mutate, HIVE_FLOOR_SELECT (default floor) is the -k expression.
#
# Ends with FLOOR FALSIFICATION: PASS (mutant failed, real passed) or FLOOR FALSIFICATION: FAIL. Exit 0 / 1.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENT="$(dirname "$HERE")"
PY="$AGENT/.venv/bin/python"
TESTS="hive_car_stack/test/test_guard_core.py"
REAL_CORE="hive_car_stack/hive_car_stack/guard_core.py"
ANCHOR="${HIVE_FLOOR_ANCHOR:-lift_wheel}"
SELECT="${HIVE_FLOOR_SELECT:-floor}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

say() { echo "[floor] $*"; }
verdict() { echo "FLOOR FALSIFICATION: $1"; exit "$2"; }

cd "$AGENT" || verdict FAIL 1
OVERRIDE_NOTE="(the gate's own test, not the real gate)"
[ -n "${HIVE_FLOOR_ANCHOR-}" ] && say "TEST OVERRIDE: HIVE_FLOOR_ANCHOR=$ANCHOR $OVERRIDE_NOTE"
[ -n "${HIVE_FLOOR_SELECT-}" ] && say "TEST OVERRIDE: HIVE_FLOOR_SELECT=$SELECT $OVERRIDE_NOTE"

# --- 1. the mutant: a copy of the package with the floor step replaced by the identity -------------------------
cp -r hive_car_stack/hive_car_stack "$TMP/hive_car_stack"
find "$TMP" -name __pycache__ -prune -exec rm -rf {} +
"$PY" - "$TMP/hive_car_stack/guard_core.py" "$ANCHOR" <<'PY' || verdict FAIL 1
import ast
import sys

path, anchor = sys.argv[1], sys.argv[2]
with open(path, encoding="utf-8") as handle:
    source = handle.read()
found = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == anchor]
if len(found) != 1:
    sys.exit(f"[floor] ANCHOR NOT FOUND: expected exactly one top-level 'def {anchor}' in guard_core.py, "
             f"found {len(found)}; the floor step must stay a function of its own")
func = found[0]
lines = source.splitlines(keepends=True)
body = f"{' ' * func.body[0].col_offset}return {func.args.args[0].arg}  # MUTANT: floor step disabled\n"
with open(path, "w", encoding="utf-8") as handle:
    handle.write("".join(lines[: func.body[0].lineno - 1] + [body] + lines[func.end_lineno:]))
PY
say "mutation (diff real -> mutant):"
diff -u "$REAL_CORE" "$TMP/hive_car_stack/guard_core.py" | sed 's/^/    /'

probe='import sys; sys.path.insert(0, sys.argv[1]); from hive_car_stack import guard_core as g
print(g.__file__, "lift_wheel(0.05, 0.15) =", g.lift_wheel(0.05, 0.15))'
say "mutant import: $("$PY" -c "$probe" "$TMP" 2>&1)"
say "real import:   $("$PY" -c "$probe" "$AGENT/hive_car_stack" 2>&1)"

# --- 2. the floor tests against the mutant, then against the real code ----------------------------------------
counts() {  # junit file -> "tests failed errors skipped" and the selected test names
  "$PY" - "$1" <<'PY'
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
cases = list(root.iter("testcase"))
outcome = {kind: [c.get("name") for c in cases if c.find(kind) is not None] for kind in ("failure", "error", "skipped")}
print(len(cases), len(outcome["failure"]), len(outcome["error"]), len(outcome["skipped"]))
print(" ".join(c.get("name") for c in cases))
print(" ".join(outcome["failure"]))
PY
}

say "floor tests against the MUTANT (they must fail):"
PYTHONPATH="$TMP${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m pytest "$TESTS" -k "$SELECT" -q --tb=line -p no:cacheprovider \
  -o pythonpath= --junitxml="$TMP/mutant.xml" >"$TMP/mutant.log" 2>&1
mutant_rc=$?
tail -15 "$TMP/mutant.log" | sed 's/^/    /'

say "floor tests against the REAL code (they must pass):"
"$PY" -m pytest "$TESTS" -k "$SELECT" -q -p no:cacheprovider --junitxml="$TMP/real.xml" >"$TMP/real.log" 2>&1
real_rc=$?
tail -15 "$TMP/real.log" | sed 's/^/    /'

# --- 3. verdict -------------------------------------------------------------------------------------------------
fail=0
if [ ! -s "$TMP/mutant.xml" ] || [ ! -s "$TMP/real.xml" ]; then
  say "no junit report from one of the runs (mutant exit $mutant_rc, real exit $real_rc)"
  verdict FAIL 1
fi
{ read -r m_tests m_failed m_errors _; read -r m_names; read -r m_failed_names; } < <(counts "$TMP/mutant.xml")
{ read -r r_tests r_failed r_errors r_skipped; read -r _; read -r _; } < <(counts "$TMP/real.xml")
say "selected (${m_tests}): $m_names"
say "mutant: exit $mutant_rc, $m_failed of $m_tests failed, $m_errors errors. Failed: ${m_failed_names:-none}"
say "real:   exit $real_rc, $r_failed of $r_tests failed, $r_errors errors, $r_skipped skipped"
for name in $m_names; do
  case "$name" in test_floor_*) ;; *) say "selection is not only floor tests: $name"; fail=1 ;; esac
done
if [ "$m_tests" -eq 0 ]; then say "no floor test was selected"; fail=1; fi
if [ "$mutant_rc" -ne 1 ] || [ "$m_failed" -lt 1 ] || [ "$m_errors" -ne 0 ]; then
  say "the floor tests did not fail against the mutant (they must, with failures and no errors)"; fail=1
fi
if [ "$real_rc" -ne 0 ] || [ "$r_failed" -ne 0 ] || [ "$r_errors" -ne 0 ] || [ "$r_skipped" -ne 0 ] \
  || [ "$r_tests" -ne "$m_tests" ]; then
  say "the floor tests did not all pass on the real code"; fail=1
fi
[ "$fail" -eq 0 ] || verdict FAIL 1
verdict PASS 0
