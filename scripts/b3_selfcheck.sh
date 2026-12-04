#!/usr/bin/env bash
# The Phase B3 laptop self-check, items a to h (the desktop items - calibrate on the real camera car, turn(+-90) and
# drive(0.5) cross-checked by the camera, the bumper before a box - run on the desktop: scripts/calibrate.py and
# scripts/move_mission.py behind one MISSION REQUEST and "go"). Every judge is first shown on a deliberately bad
# case. The car is emulated (laptop emulator, not hardware); emulator truth is read by scripts/b3_checks.py only.
# Starts and stops the emulators, the car stack and perception (VO + behaviour node); needs a clean tree.
#
#   scripts/b3_selfcheck.sh
#
# a     unit tests: the phase's bad cases by name first (refused starts, overlay refusals, frozen VO, unconfirmed ramp,
#       due calibrations, a blind bumper, VO lost), then the B3 files whole
# b     refusals on the emulator: a behaviour before any calibration (calibration_due, through AgenticROS); a
#       calibration whose VO is killed mid-way writes no overlay (VO dropout)
# c     calibrate.py writes the overlay; judged against the emulator's own values: the floors (one ramp step), the
#       motor lag (50 ms), the camera's height, pitch, roll and offset ahead of the turn axis, the signs
# d     the overlay made due (another body_digest): move_mission.py recalibrates inside the mission by itself, then
#       turn(90) and turn(-90) through AgenticROS end within 5 deg of truth, VO and the camera cross-check reported
# e     the depth bumper: a forward drive with perception down is refused (bumper_blind); with it up, drive(2.0)
#       toward the arena's east wall stops at the margin (truth gap)
# f     VO lost mid-turn (the VO process killed): stopped, failed vo_lost, the car stands (truth)
# g     no VO at all: turn(90) runs open loop, labelled open_loop, status unverified
# h     regressions: check_isolation.sh, the rule-7 grep, body_lint.py, gen_agenticros_config.py --check (the full
#       suite runs separately, all down)
#
# Raw output: runs/selfcheck/b3/<timestamp>/selfcheck.log. Last line: B3 SELF-CHECK: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/runs/selfcheck/b3/$(date -u +%Y%m%dT%H%M%S)"
CAMERA=camera_01  # isolation-ok: the B3 gate's car is emulated camera_01
RULE7='camera_01|lidar_01|gripper_01'  # isolation-ok: the rule-7 grep's own pattern (phase text)
SELF="$ROOT/robots/$CAMERA.self.yaml"
START=(2.8 1.6 0.0)   # the camera robot's place for the gate: facing the arena's east wall (x 4.0) 1.07 m ahead
# where the turns are judged: open floor all round (a pivot turn creeps forward under the bumper; from START a +90
# turn ends facing the crate 0.35 m away and the bumper stops it)
TURN_AT=(3.2 0.7 1.5708)
WALL_X=4.0
mkdir -p "$OUT"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
cd "$ROOT" || exit 1
say() { echo "[b3] $*"; }
run() { echo "\$ $*" >&2; "$@"; }
declare -A VERDICT
pass() { VERDICT[$1]=PASS; say "ITEM $1: PASS"; }
fail() { VERDICT[$1]=FAIL; say "ITEM $1: FAIL - $2"; }
expect_fail() {  # name, command...: a judge must refuse the bad case
  local name="$1"; shift
  echo "\$ $* (bad case)"
  if "$@"; then say "BAD CASE NOT REFUSED: $name"; return 1; fi
  say "bad case refused as it must be: $name"; return 0
}
up_all() {
  run bash "$HERE/emulators_up.sh" 2>&1 | tail -1 | tee "$OUT/emu.txt"
  grep -q "EMULATORS: UP" "$OUT/emu.txt" || return 1
  run "$PY" "$HERE/b3_checks.py" pose "${START[@]}" >/dev/null || return 1
  run bash "$HERE/car_stack_up.sh" --robot "$CAMERA" 2>&1 | tail -1 | grep -q "CAR STACK: UP" || return 1
  run bash "$HERE/perception_up.sh" "$CAMERA" 2>&1 | tail -3 | tee "$OUT/perception.txt"
  grep -q "PERCEPTION: UP" "$OUT/perception.txt"
}
down_all() {
  bash "$HERE/perception_down.sh" >/dev/null 2>&1
  bash "$HERE/car_stack_down.sh" >/dev/null 2>&1
  bash "$HERE/emulators_down.sh" >/dev/null 2>&1
}
leave_tree() {  # the gate's overlay goes to the run directory: tests that load the real robots must not see it
  down_all
  [ -f "$SELF" ] && mv "$SELF" "$OUT/final.self.yaml"
}
trap leave_tree EXIT
verdict() {
  local all=PASS item
  for item in setup a b c d e f g h; do
    say "$item: ${VERDICT[$item]:-FAIL}"
    [ "${VERDICT[$item]:-FAIL}" = PASS ] || all=FAIL
  done
  say "raw output: $OUT/selfcheck.log"
  echo "B3 SELF-CHECK: $all"
  [ "$all" = PASS ]
}
mission() {  # out_name, steps...: one move_mission.py run, its mission.json under $OUT/<out_name>
  local name="$1"; shift
  local args=()
  for s in "$@"; do args+=(--step "$s"); done
  run timeout 600 "$PY" "$HERE/move_mission.py" "$CAMERA" "${args[@]}" --out "$OUT/$name" > "$OUT/$name.log" 2>&1
  grep -E "calibration due|CALIBRATION:|^\[mission\]|^\||MISSION:" "$OUT/$name.log" | tail -16
}

export HIVE_FLEET=laptop
say "profile: $("$PY" "$HERE/fleet.py" profile)   commit: $(git rev-parse --short HEAD)   $(date -u +%FT%TZ)"
say "emulated car $CAMERA (laptop emulator, not hardware); truth read by b3_checks.py only"
dirty="$(git status --porcelain --untracked-files=no)"
[ -z "$dirty" ] || { say "the tree is not clean:"; echo "$dirty"; say "commit or stash first"; echo "B3 SELF-CHECK: FAIL"; exit 1; }
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
set +u; source "$HOME/hive_ws/install/setup.bash"; set -u
command -v node >/dev/null || source "$HOME/.nvm/nvm.sh" >/dev/null 2>&1
rm -f "$SELF"
pass setup

# ===== a. unit tests
say "===== a. unit tests: the bad cases by name, then the B3 files whole"
ok=1
B3_TESTS=(hive_agent/test/test_calib.py hive_car_stack/test/test_behavior_core.py scripts/tests/test_b3.py)
run "$PY" -m pytest -v -p no:cacheprovider "${B3_TESTS[@]}" -k \
  "refuse or refusal or due or frozen or needs_a_confirmed or blind or vo_lost or silent or never_reads" 2>&1 \
  | grep -E "PASSED|FAILED|ERROR|passed|failed" | tail -30
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "a: a bad-case test failed"; }
run "$PY" -m pytest -q -p no:cacheprovider "${B3_TESTS[@]}" 2>&1 | tail -2
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "a: the B3 tests failed"; }
[ "$ok" -eq 1 ] && pass a || fail a "unit tests"

up_all || { fail b "the emulated fleet did not come up"; verdict; exit 1; }

# ===== b. refusals on the emulator
say "===== b. refusals: a behaviour before calibration; a calibration whose VO dies"
ok=1
run "$PY" "$HERE/b3_checks.py" call turn 90 --expect calibration_due 2>&1 | tail -2 | tee "$OUT/b_due.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] && say "bad case refused as it must be: turn before any calibration (calibration_due)" \
  || { ok=0; say "BAD CASE NOT REFUSED: turn before any calibration"; }
"$PY" "$HERE/b3_checks.py" kill-vo --after 25 > "$OUT/b_kill.txt" 2>&1 &
KILLER=$!
run timeout 400 "$PY" "$HERE/calibrate.py" "$CAMERA" 2>&1 | tail -4 | tee "$OUT/b_calib.txt"
wait "$KILLER"; cat "$OUT/b_kill.txt"
grep -q "CALIBRATION: REFUSED .*VO dropout" "$OUT/b_calib.txt" && [ ! -f "$SELF" ] \
  && say "bad case refused as it must be: a calibration with a VO dropout wrote no overlay" \
  || { ok=0; say "BAD CASE NOT REFUSED: calibration with a VO dropout (overlay: $(ls "$SELF" 2>/dev/null))"; }
run bash "$HERE/perception_down.sh" "$CAMERA" | tail -1
run bash "$HERE/perception_up.sh" "$CAMERA" 2>&1 | tail -1 | grep -q "PERCEPTION: UP" || ok=0
[ "$ok" -eq 1 ] && pass b || fail b "refusals"

# ===== c. calibrate
say "===== c. calibrate.py, judged against the emulator's own values"
ok=1
run timeout 400 "$PY" "$HERE/calibrate.py" "$CAMERA" 2>&1 | tail -26 | tee "$OUT/c_calib.txt"
grep -q "CALIBRATION: WRITTEN" "$OUT/c_calib.txt" || { ok=0; say "c: no overlay written"; }
if [ -f "$SELF" ]; then
  cp "$SELF" "$OUT/c_self.yaml"
  expect_fail "judge-calib on commanded-looking values" "$PY" "$HERE/b3_checks.py" judge-calib --self "$SELF" --bad || ok=0
  run "$PY" "$HERE/b3_checks.py" judge-calib --self "$SELF" || ok=0
fi
[ "$ok" -eq 1 ] && pass c || fail c "calibration"

# ===== d. staleness, then turns through AgenticROS
say "===== d. the overlay made due (another body_digest): the mission recalibrates by itself, then turn(+-90)"
ok=1
sed -i 's/^body_digest: .*/body_digest: "another-body-b3-gate"/' "$SELF"   # a string (a bare 000... reads as 0)
run "$PY" "$HERE/b3_checks.py" pose "${START[@]}" >/dev/null
mission d_recal turn:45
grep -q "calibration due" "$OUT/d_recal.log" && grep -q "CALIBRATION: WRITTEN" "$OUT/d_recal.log" \
  && say "the due calibration ran inside the mission, by itself" || { ok=0; say "d: no recalibration inside the mission"; }
# each turn is judged from truth taken right before it (the calibration's own steps leave the robot turned a little)
run "$PY" "$HERE/b3_checks.py" pose "${TURN_AT[@]}" >/dev/null
run "$PY" "$HERE/b3_checks.py" truth --out "$OUT/d_before.json"
mission d_turns turn:90
run "$PY" "$HERE/b3_checks.py" truth --out "$OUT/d_after1.json"
mission d_turn2 turn:-90
run "$PY" "$HERE/b3_checks.py" truth --out "$OUT/d_after2.json"
expect_fail "judge-turn on a bad report" "$PY" "$HERE/b3_checks.py" judge-turn --before "$OUT/d_before.json" \
  --after "$OUT/d_before.json" --mission "$OUT/d_turns/mission.json" --step 0 --bad || ok=0
run "$PY" "$HERE/b3_checks.py" judge-turn --before "$OUT/d_before.json" --after "$OUT/d_after1.json" \
  --mission "$OUT/d_turns/mission.json" --step 0 || ok=0
run "$PY" "$HERE/b3_checks.py" judge-turn --before "$OUT/d_after1.json" --after "$OUT/d_after2.json" \
  --mission "$OUT/d_turn2/mission.json" --step 0 || ok=0
[ "$ok" -eq 1 ] && pass d || fail d "turns"

# ===== e. the depth bumper
say "===== e. the depth bumper: blind refused, then drive(2.0) toward the east wall stops at the margin"
ok=1
run "$PY" "$HERE/b3_checks.py" pose "${START[@]}" >/dev/null
PERC_PGID="$(sed -n 's/^PERCEPTION_PGID=//p' "$ROOT/runs/perception/$CAMERA.env")"
kill -INT -- "-$PERC_PGID" 2>/dev/null; sleep 3
run "$PY" "$HERE/b3_checks.py" call drive 0.5 --expect bumper_blind 2>&1 | tail -1 | tee "$OUT/e_blind.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] && say "bad case refused as it must be: a forward drive with the bumper blind" \
  || { ok=0; say "BAD CASE NOT REFUSED: a forward drive with the bumper blind"; }
run bash "$HERE/perception_down.sh" "$CAMERA" | tail -1
run bash "$HERE/perception_up.sh" "$CAMERA" 2>&1 | tail -1 | grep -q "PERCEPTION: UP" || ok=0
mission e_wall drive:2.0
run "$PY" "$HERE/b3_checks.py" truth --out "$OUT/e_after.json"
MARGIN="$("$PY" -c "import sys; sys.path.insert(0, 'hive_agent'); from hive_agent.policy import load_policy; print(load_policy('arena/policy.yaml').value('behavior.margin_m'))")"
expect_fail "judge-wall on a bad report" "$PY" "$HERE/b3_checks.py" judge-wall --after "$OUT/e_after.json" \
  --mission "$OUT/e_wall/mission.json" --step 0 --margin "$MARGIN" --front-x 9.0 || ok=0
run "$PY" "$HERE/b3_checks.py" judge-wall --after "$OUT/e_after.json" --mission "$OUT/e_wall/mission.json" --step 0 \
  --margin "$MARGIN" --front-x "$WALL_X" || ok=0
[ "$ok" -eq 1 ] && pass e || fail e "bumper"

# ===== f. VO lost mid-turn
say "===== f. VO lost mid-turn: stop, vo_lost"
ok=1
run "$PY" "$HERE/b3_checks.py" pose "${START[@]}" >/dev/null
"$PY" "$HERE/b3_checks.py" kill-vo --after 1.5 --after-start > "$OUT/f_kill.txt" 2>&1 &   # mid-turn
KILLER=$!
mission f_lost turn:270
wait "$KILLER"; cat "$OUT/f_kill.txt"
run "$PY" "$HERE/b3_checks.py" truth --out "$OUT/f_after.json"; sleep 1
run "$PY" "$HERE/b3_checks.py" truth --out "$OUT/f_after2.json"
run "$PY" "$HERE/b3_checks.py" judge-vo-lost --mission "$OUT/f_lost/mission.json" --step 0 --after "$OUT/f_after.json" \
  --after2 "$OUT/f_after2.json" || ok=0
[ "$ok" -eq 1 ] && pass f || fail f "vo lost"

# ===== g. no VO at all: open loop
say "===== g. no VO at all: an open-loop turn, labelled"
ok=1
run "$PY" "$HERE/b3_checks.py" pose "${TURN_AT[@]}" >/dev/null   # open floor: a pivot creeps forward
run "$PY" "$HERE/b3_checks.py" truth --out "$OUT/g_before.json"
mission g_open turn:90
run "$PY" "$HERE/b3_checks.py" truth --out "$OUT/g_after.json"
run "$PY" "$HERE/b3_checks.py" judge-open-loop --before "$OUT/g_before.json" --after "$OUT/g_after.json" \
  --mission "$OUT/g_open/mission.json" --step 0 || ok=0
[ "$ok" -eq 1 ] && pass g || fail g "open loop"
down_all

# ===== h. regressions
say "===== h. regressions"
ok=1
run bash "$HERE/check_isolation.sh" 2>&1 | tail -2 | tee "$OUT/h_iso.txt"
grep -q "ISOLATION: PASS" "$OUT/h_iso.txt" || ok=0
hits="$(git grep -nE "$RULE7" -- hive_agent/hive_agent || true)"
[ -z "$hits" ] && say "rule-7 grep: empty" || { ok=0; say "rule-7 grep:"; echo "$hits"; }
run "$PY" "$HERE/body_lint.py" 2>&1 | tail -1
run "$PY" "$HERE/gen_agenticros_config.py" --profile laptop --check 2>&1 | tail -2
[ "${PIPESTATUS[0]}" -eq 0 ] || ok=0
[ "$ok" -eq 1 ] && pass h || fail h "regressions"
verdict
