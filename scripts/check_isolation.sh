#!/usr/bin/env bash
# Isolation gate: the agent code cannot reach the emulator.
#
#   scripts/check_isolation.sh [--root DIR]      (default: this repo)
#
# Four git greps, each over tracked AND untracked-but-not-ignored files (git grep --untracked), so a
# new file is judged before it is committed:
#   1. nothing under hive_agent/ names hive_car_emulator;
#   2. no car id literal in the agent core (hive_agent/hive_agent);
#   3. nothing under hive_agent/ or hive_car_stack/ names the emulator control channel;
#   4. no car id literal in emulator package code or in scripts/*.py, scripts/*.sh. Tests, docs and
#      data files may name car ids. A rule-4 line carrying "isolation-ok: <reason>" is printed as a
#      note instead of failing; the marker without a reason does not count.
# A match is a FAIL. A git grep error (exit status above 1) is a FAIL, never "empty".
# Prints each command and its raw output, then ISOLATION: PASS or ISOLATION: FAIL.
# Exit status: 0 pass, 1 fail, 2 usage.
#
# Written so that rule 4 can judge this file too: the car-id pattern is spelled
# (camera|lidar|gripper)_01. Rule 4 uses the :(glob) pathspec magic because a plain 'scripts/*.py'
# pathspec lets * cross '/' and would also judge scripts/tests/*.py.
set -uo pipefail

usage() { echo "usage: check_isolation.sh [--root DIR]" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
while [ $# -gt 0 ]; do
  case "$1" in
    --root) [ $# -ge 2 ] || usage; ROOT="$2"; shift 2 ;;
    -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) usage ;;
  esac
done
[ -d "$ROOT" ] || { echo "check_isolation: --root $ROOT is not a directory" >&2; exit 2; }

CAR_IDS='(camera|lidar|gripper)_01'
CONTROL_CHANNEL='control_client|EmulatorControl|emu_ctl|/emu/|emulator_control'
MARKER='isolation-ok:[[:space:]]*[^[:space:]]'
ERR_FILE="$(mktemp)"
trap 'rm -f "$ERR_FILE"' EXIT
failed=0

say() { echo "[isolation] $*"; }
verdict_fail() { echo "ISOLATION: FAIL"; exit 1; }

# The command as it can be pasted into a shell.
show_cmd() {
  local arg line="\$ git -C $ROOT grep --untracked"
  for arg in "$@"; do
    case "$arg" in
      *[!A-Za-z0-9_./=-]*) line="$line '$arg'" ;;
      *) line="$line $arg" ;;
    esac
  done
  echo "$line"
}

# run_rule <number> <title> <marker allowed: 0|1> <git grep arguments...>
run_rule() {
  local rule="$1" title="$2" marker_ok="$3"
  shift 3
  local out status notes violations line
  say "rule $rule ($title)"
  show_cmd "$@"
  out="$(git -C "$ROOT" grep --untracked "$@" 2>"$ERR_FILE")"
  status=$?
  [ -n "$out" ] && printf '%s\n' "$out"
  [ -s "$ERR_FILE" ] && cat "$ERR_FILE"
  if [ "$status" -gt 1 ]; then
    say "rule $rule: FAIL (git grep error, exit status $status)"
    failed=1
    return
  fi
  if [ "$status" -eq 1 ]; then
    say "rule $rule: ok (no match)"
    return
  fi
  notes=""
  violations="$out"
  if [ "$marker_ok" -eq 1 ]; then
    notes="$(grep -E -- "$MARKER" <<<"$out" || true)"
    violations="$(grep -vE -- "$MARKER" <<<"$out" || true)"
  fi
  while IFS= read -r line; do
    [ -n "$line" ] && say "note (isolation-ok): $line"
  done <<<"$notes"
  if [ -n "$violations" ]; then
    say "rule $rule: FAIL ($(grep -c . <<<"$violations") matching lines)"
    failed=1
  else
    say "rule $rule: ok (only isolation-ok lines)"
  fi
}

say "root $ROOT"
# Pathspecs are relative to --root: below the top of a work tree every grep would come back empty.
if ! top="$(git -C "$ROOT" rev-parse --show-toplevel 2>&1)"; then
  say "FAIL: $ROOT is not a git work tree: $top"
  verdict_fail
fi
if [ "$(cd "$ROOT" && pwd -P)" != "$(cd "$top" && pwd -P)" ]; then
  say "FAIL: --root must be the top of a git work tree ($top), got $ROOT"
  verdict_fail
fi

run_rule 1 "nothing under hive_agent/ names hive_car_emulator" 0 \
  -n hive_car_emulator -- hive_agent/
run_rule 2 "no car id literal in the agent core" 0 \
  -nE "$CAR_IDS" -- hive_agent/hive_agent
run_rule 3 "hive_agent/ and hive_car_stack/ never name the emulator control channel" 0 \
  -nE "$CONTROL_CHANNEL" -- hive_agent hive_car_stack
run_rule 4 "no car id literal in emulator package code or scripts" 1 \
  -nE "$CAR_IDS" -- hive_car_emulator/hive_car_emulator ':(glob)scripts/*.py' ':(glob)scripts/*.sh'

[ "$failed" -eq 0 ] || verdict_fail
echo "ISOLATION: PASS"
