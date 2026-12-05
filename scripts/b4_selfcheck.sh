#!/usr/bin/env bash
# Phase B4 laptop gate, on the laptop emulator (not hardware). The desktop gate (the real cam car: 5 runs placed by
# the operator, one green-only run) runs scripts/agent_console.py with the operator.
#
# a     unit tests: the gate's three refusals by name (a call outside the tool list; a forward move into a blocked
#       corridor; finish without a passing verifier, after which the loop continues), then the B4 files whole
# setup the fleet with the camera robot (fleet_up.sh --robot: emulator, cmd guard, instance), perception_up.sh
#       (perception, VO, behaviour node), calibrate.py --if-due (self-calibration, a mission; no request on the
#       emulator)
# b     the model: red_block_1 moved behind the divider wall and out of the first view (judged by truth before the
#       run); agent_console.py "find the red box" with the instance's .env model; judged by truth: FOUND, the car
#       stopped facing the block within approach.bearing_tol_deg and stop_m + approach.range_tol_m (plus judge slack,
#       scripts/b4_checks.py), not touching it, every step labelled model. The judge first refuses a hand-made bad
#       case (rule 2).
# c     the fallback: the same scene, the fleet restarted with HIVE_AGENT_LLM_ENDPOINTS= HIVE_AGENT_LLM_BASE_URL=
#       HIVE_AGENT_LLM_MODEL= (no model configured: an empty variable in the environment wins over .env, B4.1),
#       judged the same, every step labelled fallback
# d     regressions: the rule-7 grep, check_isolation.sh
#
# Emulator truth is read by scripts/b4_checks.py and a13_checks.py only (domain 99), never by an agent.
# Needs systemd-timesyncd stopped (KNOWN_FLAKES: the WSL clock steps break the freshness and pose-age gates), as A10/A11.
# Raw output: runs/selfcheck/b4/<timestamp>/selfcheck.log. Last line: B4 SELF-CHECK: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/runs/selfcheck/b4/$(date -u +%Y%m%dT%H%M%S)"
CAMERA=camera_01  # isolation-ok: the B4 gate's car is emulated camera_01
RULE7='camera_01|lidar_01|gripper_01'  # isolation-ok: the rule-7 grep's own pattern (phase text)
SELF="$ROOT/robots/$CAMERA.self.yaml"
OID=red_block_1; LABEL=red_block
CALIB_AT=(2.8 1.6 0.0)      # the B3 gate's calibration place: facing the arena's east wall 1.07 m ahead
START=(2.0 2.5 0.0)         # east of the divider wall (x 1.2, y 2.1-3.0), facing +x, away from the block
HIDDEN_XY=(0.6 2.6)         # in the pocket west of the divider: behind the wall and behind the car
GOAL="find the red box"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
cd "$ROOT" || exit 1
say() { echo "[b4] $*"; }
run() { echo "\$ $*" >&2; "$@"; }
declare -A VERDICT
pass() { VERDICT[$1]=PASS; say "ITEM $1: PASS"; }
fail() { VERDICT[$1]=FAIL; say "ITEM $1: FAIL - $2"; }
emu() { run "$PY" "$HERE/emu_ctl.py" "$@" | tail -1; }
block_json() {  # id label color x y
  echo "{\"id\": \"$1\", \"label\": \"$2\", \"color\": \"$3\", \"center\": [$4, $5], \"yaw\": 0.0, \"size_m\": 0.05, \"mass_kg\": 0.10}"
}
down_all() {
  bash "$HERE/perception_down.sh" >/dev/null 2>&1
  bash "$HERE/fleet_down.sh" >/dev/null 2>&1
}
MAIN_TREE="$HOME/hive_ws/src/agent"
BUILT_FROM_WORKTREE=0
build_from_root() {  # fleet_up.sh builds the shared install from src/agent (scripts/build_ws.sh): from a worktree, the
                     # agent packages are built from this tree first (the install then matches it); leave_tree rebuilds
                     # them from src/agent
  [ "$(readlink -f "$ROOT")" = "$(readlink -f "$MAIN_TREE")" ] && return 0
  say "worktree run: building hive_agent, hive_car_stack, hive_car_emulator from $ROOT into ~/hive_ws/install"
  BUILT_FROM_WORKTREE=1
  (unset VIRTUAL_ENV; set +u; source /opt/ros/jazzy/setup.bash; set -u; cd "$HOME/hive_ws" \
    && colcon build --base-paths "$ROOT" --packages-select hive_agent hive_car_stack hive_car_emulator) \
    >"$OUT/build_worktree.log" 2>&1 || { tail -5 "$OUT/build_worktree.log"; return 1; }
  tail -1 "$OUT/build_worktree.log"
}
leave_tree() {  # the run's overlay goes to the run directory: tests that load the real robots must not see it
  down_all
  [ -f "$SELF" ] && mv "$SELF" "$OUT/final.self.yaml"
  if [ "$BUILT_FROM_WORKTREE" -eq 1 ]; then
    (unset VIRTUAL_ENV; bash "$MAIN_TREE/scripts/build_ws.sh" agent) >"$OUT/build_main.log" 2>&1 \
      && say "the install is built from $MAIN_TREE again" || say "REBUILD FROM $MAIN_TREE FAILED: see $OUT/build_main.log"
  fi
}
trap leave_tree EXIT
verdict() {
  local all=PASS item
  for item in setup a b c d; do
    say "$item: ${VERDICT[$item]:-FAIL}"
    [ "${VERDICT[$item]:-FAIL}" = PASS ] || all=FAIL
  done
  say "raw output: $OUT/selfcheck.log"
  echo "B4 SELF-CHECK: $all"
  [ "$all" = PASS ]
}
up() {  # [env assignments...]: the fleet with the camera robot, then its perception and behaviour nodes
  run env "$@" bash "$HERE/fleet_up.sh" --robot "$CAMERA" 2>&1 | tail -3
  [ "${PIPESTATUS[0]}" -eq 0 ] || return 1
  run bash "$HERE/perception_up.sh" "$CAMERA" 2>&1 | tail -1 | grep -q "PERCEPTION: UP"
}
scene() {  # the car on START facing away, the block behind the divider; truth confirms it is hidden
  emu reset >/dev/null
  run "$PY" "$HERE/a13_checks.py" pose "$CAMERA" "${START[@]}" | tail -1
  emu remove-block "$OID"
  emu place-block "$(block_json "$OID" "$LABEL" red "${HIDDEN_XY[@]}")"
  sleep 2
  run "$PY" "$HERE/b4_checks.py" hidden "$CAMERA" "$OID"
}
find_run() {  # tag source: one console goal, its transcript, then truth and the judge (bad case first)
  local tag=$1 source=$2 ok=1
  scene || { say "$tag: the block is not hidden from the start"; return 1; }
  printf '%s\nquit\n' "$GOAL" | ROS_DOMAIN_ID="$HIVE_DOMAIN" HIVE_FLEET=laptop timeout 700 \
    "$PY" "$HERE/agent_console.py" "$CAMERA" >"$OUT/$tag.txt" 2>&1
  echo "----- console transcript ($tag)"; cat "$OUT/$tag.txt"; echo "----- end"
  sleep 2
  run "$PY" "$HERE/b4_checks.py" geo "$CAMERA" "$OID" | tee "$OUT/${tag}_geo.json"
  echo "\$ b4_checks.py judge ... --bad (bad case)"
  if "$PY" "$HERE/b4_checks.py" judge --geo "$OUT/${tag}_geo.json" --console "$OUT/$tag.txt" --source "$source" \
       --bad; then
    say "BAD CASE NOT REFUSED: a found run 25 deg off the block"; ok=0
  else
    say "bad case refused as it must be: a found run 25 deg off the block"
  fi
  run "$PY" "$HERE/b4_checks.py" judge --geo "$OUT/${tag}_geo.json" --console "$OUT/$tag.txt" --source "$source" \
    || ok=0
  [ "$ok" -eq 1 ]
}

export HIVE_FLEET=laptop
say "profile: $("$PY" "$HERE/fleet.py" profile)   commit: $(git rev-parse --short HEAD)   $(date -u +%FT%TZ)"
say "emulated car $CAMERA (laptop emulator, not hardware); truth read by b4_checks.py / a13_checks.py only"
dirty="$(git status --porcelain --untracked-files=no)"
[ -z "$dirty" ] || { say "the tree is not clean:"; echo "$dirty"; say "commit or stash first"; echo "B4 SELF-CHECK: FAIL"; exit 1; }
busy="$(pgrep -af 'hive_car_emulator|perception_node|behavior_node|hive_fake_robots' | grep -v pgrep || true)"
[ -z "$busy" ] || { say "the laptop's emulator or nodes are in use:"; echo "$busy"; echo "B4 SELF-CHECK: FAIL"; exit 1; }
if systemctl is-active --quiet systemd-timesyncd; then
  say "systemd-timesyncd is active: its steps of the slow WSL clock break the freshness and pose-age gates"
  say "(KNOWN_FLAKES 2026-11-28 and 2026-12-04); stop it first: sudo systemctl stop systemd-timesyncd"
  echo "B4 SELF-CHECK: FAIL"; exit 1
fi
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
set +u; source "$HOME/hive_ws/install/setup.bash"; set -u
command -v node >/dev/null 2>&1 || { [ -s "$HOME/.nvm/nvm.sh" ] && { set +u; source "$HOME/.nvm/nvm.sh" >/dev/null; set -u; }; }
HIVE_DOMAIN="$("$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["hive_domain_id"])' fleet.laptop.yaml)"
say "hive domain $HIVE_DOMAIN; systemd-timesyncd: $(systemctl is-active systemd-timesyncd)"
rm -f "$SELF"

# ===== a. unit tests
say "===== a. unit tests: the gate's refusals by name, then the B4 files whole"
ok=1
B4_TESTS=(hive_agent/test/test_llm_tools.py hive_agent/test/test_agent_safety.py hive_agent/test/test_agent_loop.py
          hive_agent/test/test_agent_skill.py hive_car_stack/test/test_behavior_approach.py
          scripts/tests/test_agent_console.py scripts/tests/test_b4_checks.py)
run "$PY" -m pytest -v -p no:cacheprovider hive_agent/test/test_agent_loop.py -k \
  "outside_the_tool_list or blocked_corridor or without_a_passing_verifier" 2>&1 | grep -E "PASSED|FAILED|ERROR|passed|failed"
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "a: a gate refusal test failed"; }
run "$PY" -m pytest -q -p no:cacheprovider "${B4_TESTS[@]}" 2>&1 | tail -2
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "a: the B4 tests failed"; }
[ "$ok" -eq 1 ] && pass a || fail a "unit tests"

# ===== setup
say "===== setup: the fleet with the instance's .env model, perception, self-calibration"
if build_from_root && up && run "$PY" "$HERE/a13_checks.py" pose "$CAMERA" "${CALIB_AT[@]}" | tail -1 \
   && run timeout 400 "$PY" "$HERE/calibrate.py" "$CAMERA" --if-due 2>&1 | tail -3 | tee "$OUT/calib.txt" \
   && grep -qE "CALIBRATION: (WRITTEN|FRESH)" "$OUT/calib.txt"; then
  run bash "$HERE/perception_down.sh" "$CAMERA" | tail -1          # the behaviour node starts on the new overlay
  run bash "$HERE/perception_up.sh" "$CAMERA" 2>&1 | tail -1 | grep -q "PERCEPTION: UP" && pass setup \
    || fail setup "perception did not come back up"
else
  fail setup "the fleet, perception or the calibration"
  verdict; exit 1
fi

# ===== b. the model
say "===== b. $GOAL: the block behind the divider, out of the first view; the model decides"
find_run b_model model && pass b || fail b "the model run"

# ===== c. the fallback
say "===== c. $GOAL: the same scene, no model configured (fallback)"
down_all
if up HIVE_AGENT_LLM_ENDPOINTS= HIVE_AGENT_LLM_BASE_URL= HIVE_AGENT_LLM_MODEL=; then
  find_run c_fallback fallback && pass c || fail c "the fallback run"
else
  fail c "the fleet without a model did not come up"
fi
down_all

# ===== d. regressions
say "===== d. regressions: the rule-7 grep, check_isolation.sh"
ok=1
echo "\$ git grep -nE \"$RULE7\" -- hive_agent/hive_agent"
if git grep -nE "$RULE7" -- hive_agent/hive_agent; then ok=0; say "d: a car id in the core"; else say "rule-7 grep: empty"; fi
run bash "$HERE/check_isolation.sh" 2>&1 | tail -1
[ "${PIPESTATUS[0]}" -eq 0 ] || ok=0
[ "$ok" -eq 1 ] && pass d || fail d "regressions"

verdict
