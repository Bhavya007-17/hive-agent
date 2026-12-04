#!/usr/bin/env bash
# The Phase B2 laptop self-check, items a to d (the desktop items - the detector benchmark, its contact sheet and the
# person's yes/no, node fps >= 8 and detect latency <= 300 ms - run on the desktop: scripts/perception_capture.sh,
# scripts/detector_bench.py, scripts/perception_call.py stats). Every judge is first shown on a deliberately bad case.
# The car is emulated (laptop emulator, not hardware) and the detector is emulated_color: every result says so.
# Starts and stops the emulators and the perception node; needs a clean tree (tracked files).
#
#   scripts/b2_selfcheck.sh
#
# a     the unit tests: the phase's bad cases by name first (colour, depth holes, floor fit on a wall, the sanity
#       check on a scaled depth, an unregistered depth, the emulated detector off the laptop, the tracker reseed on
#       another object, emulated depth facts that break registration, bad perception params), then the B2 files whole
# b     perception_params.py refuses a robot with no camera + depth, the emulated detector on the desktop and (the
#       unit test, by name) a desktop with no chosen detector; the desktop builds with the chosen one; the camera car
#       builds on the laptop
# c     the emulator: perception_up.sh <the camera car> UP; a second one refused; scripts/b2_checks.py: the node finds the
#       red block with emulated_color and its range matches the depth buffer and the emulator truth, the colour
#       check refuses a blue query, the floor fit gives the camera mount, the tracker follows the block; the node's
#       rate and detect round trip (laptop numbers, emulated: no threshold)
# d     regressions: check_isolation.sh, the rule-7 grep, body_lint.py, then (all down) the full suite
#
# Raw output: runs/selfcheck/b2/<timestamp>/selfcheck.log. Last line: B2 SELF-CHECK: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/runs/selfcheck/b2/$(date -u +%Y%m%dT%H%M%S)"
CAMERA=camera_01  # isolation-ok: the B2 gate's car is emulated camera_01
NO_CAMERA=lidar_01  # isolation-ok: b's bad case, a robot without a camera and a depth sensor
RULE7='camera_01|lidar_01|gripper_01'  # isolation-ok: the rule-7 grep's own pattern (phase text)
mkdir -p "$OUT"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
cd "$ROOT" || exit 1
say() { echo "[b2] $*"; }
run() { echo "\$ $*" >&2; "$@"; }
declare -A VERDICT
pass() { VERDICT[$1]=PASS; say "ITEM $1: PASS"; }
fail() { VERDICT[$1]=FAIL; say "ITEM $1: FAIL - $2"; }
expect_refused() {  # name, pattern, command...: the bad case must be refused, and for the reason the pattern names
  local name="$1" pattern="$2" text; shift 2
  echo "\$ $* (bad case)"
  if text="$("$@" 2>&1)"; then echo "$text"; say "BAD CASE NOT REFUSED: $name"; return 1; fi
  echo "$text"
  grep -qE "$pattern" <<<"$text" || { say "BAD CASE REFUSED FOR ANOTHER REASON (no /$pattern/): $name"; return 1; }
  say "bad case refused as it must be, for its reason (/$pattern/): $name"; return 0
}
cleanup() {
  bash "$HERE/perception_down.sh" "$CAMERA" >/dev/null 2>&1
  bash "$HERE/emulators_down.sh" >/dev/null 2>&1
}
trap cleanup EXIT
verdict() {
  local all=PASS item
  for item in setup a b c d; do
    say "$item: ${VERDICT[$item]:-FAIL}"
    [ "${VERDICT[$item]:-FAIL}" = PASS ] || all=FAIL
  done
  say "raw output: $OUT/selfcheck.log"
  echo "B2 SELF-CHECK: $all"
  [ "$all" = PASS ]
}

export HIVE_FLEET=laptop
say "profile: $("$PY" "$HERE/fleet.py" profile)   commit: $(git rev-parse --short HEAD)   $(date -u +%FT%TZ)"
say "emulated car $CAMERA (laptop emulator, not hardware), detector emulated_color (EMULATED)"
dirty="$(git status --porcelain --untracked-files=no)"
[ -z "$dirty" ] || { say "the tree is not clean:"; echo "$dirty"; say "commit or stash first"; echo "B2 SELF-CHECK: FAIL"; exit 1; }
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
set +u; source "$HOME/hive_ws/install/setup.bash"; set -u
pass setup

# ===== a. unit tests
say "===== a. unit tests: the bad cases by name, then the B2 files whole"
ok=1
B2_TESTS=(hive_agent/test/test_perception.py hive_agent/test/test_perception_core.py
          scripts/tests/test_detector_bench.py scripts/tests/test_perception_params.py
          hive_car_emulator/test/test_depth_facts.py hive_car_emulator/test/test_camera.py)
run "$PY" -m pytest -v -p no:cacheprovider "${B2_TESTS[@]}" -k \
  "refuse or refused or holes or wall or unregistered or another_object or break_registration" 2>&1 \
  | grep -E "PASSED|FAILED|ERROR|passed|failed" | tail -40
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "a: a bad-case test failed"; }
run "$PY" -m pytest -q -p no:cacheprovider "${B2_TESTS[@]}" 2>&1 | tail -2
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "a: the B2 tests failed"; }
[ "$ok" -eq 1 ] && pass a || fail a "unit tests"

# ===== b. perception params
say "===== b. perception params: refusals, then $CAMERA on the laptop"
ok=1
expect_refused "no camera + depth" "needs a camera and a depth sensor" \
  "$PY" "$HERE/perception_params.py" check "$NO_CAMERA" || ok=0
expect_refused "emulated detector on the desktop" "only on the laptop" \
  env HIVE_FLEET=desktop "$PY" "$HERE/perception_params.py" check "$CAMERA" --backend emulated_color || ok=0
# The desktop's detector is chosen (DESKTOP_BACKEND, DECISIONS B2): the refusal without one is the unit test, run by
# name, with DESKTOP_BACKEND None; then the desktop builds with the chosen detector and no --backend.
run "$PY" -m pytest -q -p no:cacheprovider "$ROOT/scripts/tests/test_perception_params.py" \
  -k "test_a_desktop_without_a_chosen_detector_is_refused" 2>&1 | tail -1
[ "${PIPESTATUS[0]}" -eq 0 ] && say "bad case refused as it must be (unit test): desktop with no chosen detector" \
  || { ok=0; say "BAD CASE NOT REFUSED: desktop with no chosen detector"; }
text="$(env HIVE_FLEET=desktop "$PY" "$HERE/perception_params.py" check "$CAMERA" 2>&1)" || ok=0
echo "$text"
grep -q "yolo_world" <<<"$text" || { ok=0; say "the desktop does not build with the chosen detector"; }
run "$PY" "$HERE/perception_params.py" build "$CAMERA" --out "$OUT/params" || ok=0
[ "$ok" -eq 1 ] && pass b || fail b "perception params"

# ===== c. the emulator
say "===== c. the emulator: the node finds the red block with emulated_color"
ok=1
run bash "$HERE/emulators_up.sh" 2>&1 | tail -1 | tee "$OUT/emulators_up.txt"
grep -q "EMULATORS: UP" "$OUT/emulators_up.txt" || { fail c "emulators not up"; verdict; exit 1; }
run bash "$HERE/perception_up.sh" "$CAMERA" 2>&1 | tail -3 | tee "$OUT/perception_up.txt"
grep -q "PERCEPTION: UP" "$OUT/perception_up.txt" || { fail c "perception not up"; verdict; exit 1; }
expect_refused "a second perception node for the same robot" "REFUSED: the perception node of" \
  bash "$HERE/perception_up.sh" "$CAMERA" || ok=0
(
  # shellcheck source=scripts/ros_env.sh
  source "$HERE/ros_env.sh" "$CAMERA" >/dev/null
  export PYTHONPATH="$ROOT/hive_car_stack:$ROOT/hive_agent:$HERE${PYTHONPATH:+:$PYTHONPATH}"
  run "$PY" "$HERE/b2_checks.py" run --robot "$CAMERA" --out "$OUT/emulator" || exit 1
  run "$PY" "$HERE/perception_call.py" stats --seconds 10 --queries "red block" "block" "red block" | tail -1
) || ok=0
[ "$ok" -eq 1 ] && pass c || fail c "the emulator"

# ===== d. regressions
say "===== d. regressions"
ok=1
run bash "$HERE/check_isolation.sh" 2>&1 | tail -4
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "d: check_isolation.sh failed"; }
echo "\$ git grep -nE '<the three car ids>' -- hive_agent/hive_agent"
git grep -nE "$RULE7" -- hive_agent/hive_agent
rc=$?
say "rule-7 grep exit $rc (1: no match)"
[ "$rc" -eq 1 ] || ok=0
run "$PY" "$HERE/body_lint.py" 2>&1 | grep -vE "^GAP " | tail -6
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "d: body_lint.py failed"; }
say "stopping the perception node and the emulators before the full suite"
run bash "$HERE/perception_down.sh" "$CAMERA" | tail -1
run bash "$HERE/emulators_down.sh" | tail -1
say "the full suite (ROS and the install sourced)"
run "$PY" -m pytest -q -p no:cacheprovider 2>&1 | tail -4
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "d: the full suite failed"; }
[ "$ok" -eq 1 ] && pass d || fail d "regressions"

verdict
