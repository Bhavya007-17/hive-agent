#!/usr/bin/env bash
# The Phase A4 laptop self-check, items a to f, every judge first on a deliberately bad case.
# Emulated cars (not hardware), BASELINE planner (never an LLM planner). Starts and stops the fleet, the Hive bridge
# and the Executive itself. Needs the route and the areas taught on this profile (hive-agent teach) first.
#
#   scripts/a4_selfcheck.sh
#
# a  unit tests: the four HSV cases, the step-plan validator (unknown primitive, over-limit arg), the scan
#    classifier on recorded clear and blocked scans; then scripts/a4_mutants.sh (a no-op passes, every anchored
#    mutant of the A4 code fails the tests)
# b  "check the corridor": clear (judged first against "blocked"); an emulator obstacle in the corridor: blocked
#    (judged first against "clear"), route_blocked in the observed world
# c  "take a picture of the work area": the judge refuses an export without an image, then the PNG and the image
#    observation the Executive accepted
# d  "find the red block": the emulator's red block in pickup_zone -> object_seen red_block_1 at pickup_zone (judged
#    first against "absent"); the block removed -> object_absent (judged first against "seen")
# e  one step plan per skill from /<id>/agent/plan: none before any mission (FAIL), then all three, each valid
# f  scan_stale fault: the options, the LLM choice, failed SENSOR_STALE (judged first as a fallback); then the
#    instances restarted without the API key: the deterministic fallback, the same failed SENSOR_STALE
#
# Raw output: runs/selfcheck/a4/<timestamp>/selfcheck.log. Last line: A4 SELF-CHECK: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
HIVE="${HIVE:-$HOME/hive_ws/src/hive}"
OUT="$ROOT/runs/selfcheck/a4/$(date -u +%Y%m%dT%H%M%S)"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
say() { echo "[a4] $*"; }
run() { echo "\$ $*"; "$@"; }
declare -A VERDICT
pass() { VERDICT[$1]=PASS; say "ITEM $1: PASS"; }
fail() { VERDICT[$1]=FAIL; say "ITEM $1: FAIL - $2"; }
expect_fail() {  # name, command...: the bad case must be refused
  local name="$1"; shift
  echo "\$ $* (bad case)"
  if "$@"; then say "BAD CASE NOT REFUSED: $name"; return 1; fi
  say "bad case refused as it must be: $name"; return 0
}
BG=""
stop_bg() {
  local entry
  for entry in $BG; do kill -TERM -- "-$entry" 2>/dev/null; done
  for _ in $(seq 1 40); do
    local alive=0; for entry in $BG; do kill -0 -- "-$entry" 2>/dev/null && alive=1; done
    [ $alive -eq 0 ] && break; sleep 0.25
  done
  for entry in $BG; do kill -KILL -- "-$entry" 2>/dev/null; done
  BG=""
}
cleanup() { stop_bg; bash "$HERE/fleet_down.sh" >/dev/null 2>&1; }
trap cleanup EXIT
port_listening() { ss -ltn 2>/dev/null | grep -qE "[:.]$1[[:space:]]"; }

say "profile: $(python3 "$HERE/fleet_probe.py" plan | head -1)"
[ "$(python3 "$HERE/fleet_probe.py" plan | head -1)" = "FLEET_PROFILE=laptop" ] \
  || { say "this is the LAPTOP self-check; items g and h (desktop) belong to Phase D"; echo "A4 SELF-CHECK: FAIL"; exit 1; }
say "commit: $(git -C "$ROOT" rev-parse --short HEAD)  tree: $(git -C "$ROOT" status --short | wc -l) changed path(s)"
git -C "$ROOT" status --short

source "$HERE/ros_local_env.sh"
set +u; source "$HOME/hive_ws/install/setup.bash"; set -u
export ROS_DOMAIN_ID=77
export PATH="$ROOT/.venv/bin:$PATH"
command -v node >/dev/null 2>&1 || source "$HOME/.nvm/nvm.sh" >/dev/null
echo "\$ python scripts/a1_checks.py roles"
"$PY" "$HERE/a1_checks.py" roles | tee "$OUT/roles.txt"
role() { sed -n "s/^role $1 \([a-z0-9_]*\)$/\1/p" "$OUT/roles.txt"; }
CAM="$(role camera)"; LIDAR="$(role lidar)"
[ -n "$CAM" ] && [ -n "$LIDAR" ] || { say "roles not resolved"; echo "A4 SELF-CHECK: FAIL"; exit 1; }
# the scene: an obstacle on the corridor's first leg (inside the region taught for the route); override with A4_OBSTACLE
OBSTACLE_DEFAULT='{"id": "a4_box", "shape": "box", "center": [2.0, 0.55], "size": [0.2, 0.2], "yaw": 0.0, "height_m": 0.25}'
OBSTACLE="${A4_OBSTACLE:-$OBSTACLE_DEFAULT}"

say "===== preconditions: the arena lints, the route and the areas are taught on this profile"
run python3 "$HERE/arena.py" lint || { echo "A4 SELF-CHECK: FAIL"; exit 1; }
"$PY" - "$ROOT" "$LIDAR" "$CAM" <<'PY' || { echo "A4 SELF-CHECK: FAIL"; exit 1; }
import sys
sys.path.insert(0, sys.argv[1] + "/hive_agent")
from hive_agent.teach import store
root, lidar, cam = sys.argv[1:]
t = store.load_view(root, "laptop").teach
need = [("route", "pickup_corridor", lidar, t.route("pickup_corridor", lidar))] + [
    ("area", a, cam, t.area(a, cam)) for a in ("work_area", "pickup_zone")]
for kind, sid, rid, entry in need:
    print(f"taught {kind} {sid} {rid}: " + ("MISSING" if entry is None else
          f"{entry.evidence} on {entry.profile}, {entry.taught_at}"))
sys.exit(1 if any(e is None for *_, e in need) else 0)
PY

# ---------------------------------------------------------------------------------------------- a
say "===== a. unit tests"
afail=0
run "$PY" -m pytest -v -p no:cacheprovider \
  "hive_agent/test/test_vision.py::test_red_square_on_noise_is_found" \
  "hive_agent/test/test_vision.py::test_blob_below_the_floor_is_ignored" \
  "hive_agent/test/test_vision.py::test_brown_and_grey_are_not_red" \
  "hive_agent/test/test_vision.py::test_hue_178_is_still_red" \
  "hive_agent/test/test_step_plan.py::test_bad_steps_are_rejected" \
  "hive_agent/test/test_step_plan.py::test_good_scan_plan_passes" \
  hive_agent/test/test_scan_recorded.py 2>&1 | tee "$OUT/a_tests.txt" | grep -E "PASSED|FAILED|ERROR|REJECTED|passed|failed"
# pytest -v decorates its summary: "===== 28 passed in 0.94s ====="
tail -n 1 "$OUT/a_tests.txt" | grep -qE "[0-9]+ passed" && ! grep -qE "FAILED|ERROR|[0-9]+ (failed|error)" \
  "$OUT/a_tests.txt" || { say "the named unit tests did not all pass"; afail=1; }
run "$PY" -m pytest -q -p no:cacheprovider hive_agent/test/test_vision.py hive_agent/test/test_scan_classify.py \
  hive_agent/test/test_scan_recorded.py hive_agent/test/test_step_plan.py hive_agent/test/test_teach_model.py \
  hive_agent/test/test_teach_store.py hive_agent/test/test_teach_cli.py hive_agent/test/test_llm_client.py \
  hive_agent/test/test_skills.py hive_agent/test/test_reading.py scripts/tests/test_arena.py \
  scripts/tests/test_exec_e2e.py 2>&1 | tail -n 2 || { say "the A4 unit tests did not all pass"; afail=1; }
run bash "$HERE/a4_mutants.sh" "$OUT/mutants" || afail=1
[ $afail -eq 0 ] && pass a || fail a "unit tests or mutants"

# ---------------------------------------------------------------------------------------------- the fleet
start_bridge() {
  port_listening 8790 && { say "port 8790 already listens"; return 1; }
  ROSBRIDGE_URL=ws://127.0.0.1:9090 HIVE_BRIDGE_PORT=8790 setsid node "$HIVE/bridge/server.mjs" >"$OUT/bridge_$1.log" 2>&1 &
  BG="$BG $!"
  for _ in $(seq 1 60); do port_listening 8790 && return 0; sleep 0.25; done
  say "the bridge did not listen"; return 1
}
exec_up() {
  port_listening 8788 && { say "port 8788 already listens"; return 1; }
  # shellcheck disable=SC2016
  HIVE_AGENT_ROOT="$ROOT" HIVE_GATEWAY=synapse HIVE_DEFAULT_PLANNER=baseline HIVE_EXEC_PORT=8788 \
    setsid bash -c 'cd "$1" && exec "$2" -m hive_exec' _ "$HIVE/backend" "$PY" >"$OUT/executive_$1.log" 2>&1 &
  BG="$BG $!"
  for _ in $(seq 1 120); do
    curl -s --max-time 2 http://127.0.0.1:8788/api/exec/health >/dev/null 2>&1 && return 0; sleep 0.5
  done
  say "the Executive did not answer"; return 1
}
hive_up() {  # label: the pinned Hive checkout on the v2-patched core (A9), the fleet, the bridge, the Executive
  HIVE="$HIVE" run "$PY" "$HERE/hive_pin_check.py" || return 1
  run bash "$HERE/fleet_up.sh" || return 1
  start_bridge "$1" && exec_up "$1"
}
hive_down() { stop_bg; run bash "$HERE/fleet_down.sh"; }
e2e() {  # name, exec_e2e args...
  local name="$1"; shift
  run "$PY" "$HERE/exec_e2e.py" --out "$OUT/$name.json" "$@" | tee "$OUT/$name.txt"
}

hive_up main || { fail b "fleet"; fail c "fleet"; fail d "fleet"; fail e "fleet"; fail f "fleet"; }

# ---------------------------------------------------------------------------------------------- e (bad case)
say "===== e (bad case first): no step plan before any mission"
efail=0
expect_fail "plans before any mission" "$PY" "$HERE/a4_checks.py" plans --seconds 3 || efail=1

# ---------------------------------------------------------------------------------------------- b
say "===== b. check the corridor"
bfail=0
e2e b_clear --command "check the corridor" --emu-reset
expect_fail "clear run judged as blocked" "$PY" "$HERE/a4_checks.py" judge-route "$OUT/b_clear.json" --expect blocked || bfail=1
run "$PY" "$HERE/a4_checks.py" judge-route "$OUT/b_clear.json" --expect clear || bfail=1
e2e b_blocked --command "check the corridor" --emu-reset --add-obstacle "$OBSTACLE"
expect_fail "blocked run judged as clear" "$PY" "$HERE/a4_checks.py" judge-route "$OUT/b_blocked.json" --expect clear || bfail=1
run "$PY" "$HERE/a4_checks.py" judge-route "$OUT/b_blocked.json" --expect blocked || bfail=1
[ $bfail -eq 0 ] && pass b || fail b "route"

# ---------------------------------------------------------------------------------------------- c
say "===== c. take a picture of the work area"
cfail=0
expect_fail "an export without an image" "$PY" "$HERE/a4_checks.py" judge-image "$OUT/b_clear.json" || cfail=1
e2e c_picture --command "take a picture of the work area" --emu-reset
run "$PY" "$HERE/a4_checks.py" judge-image "$OUT/c_picture.json" || cfail=1
[ $cfail -eq 0 ] && pass c || fail c "image"

# ---------------------------------------------------------------------------------------------- d
say "===== d. find the red block"
dfail=0
e2e d_seen --command "find the red block" --emu-reset
expect_fail "seen run judged as absent" "$PY" "$HERE/a4_checks.py" judge-inspect "$OUT/d_seen.json" --expect absent || dfail=1
run "$PY" "$HERE/a4_checks.py" judge-inspect "$OUT/d_seen.json" --expect seen --id red_block_1 --location pickup_zone || dfail=1
e2e d_absent --command "find the red block" --emu-reset --remove-block red_block_1
expect_fail "absent run judged as seen" "$PY" "$HERE/a4_checks.py" judge-inspect "$OUT/d_absent.json" --expect seen \
  --id red_block_1 --location pickup_zone || dfail=1
run "$PY" "$HERE/a4_checks.py" judge-inspect "$OUT/d_absent.json" --expect absent || dfail=1
run "$PY" "$HERE/emu_ctl.py" reset >/dev/null
[ $dfail -eq 0 ] && pass d || fail d "inspect"

# ---------------------------------------------------------------------------------------------- e
say "===== e. one step plan per skill from /<id>/agent/plan"
run "$PY" "$HERE/a4_checks.py" plans --seconds 3 --out "$OUT/e_plans.json" || efail=1
[ $efail -eq 0 ] && pass e || fail e "plans"

# ---------------------------------------------------------------------------------------------- f
say "===== f. scan_stale: the LLM chooses the recovery, then the deterministic fallback without the API key"
ffail=0
run "$PY" "$HERE/llm_probe.py" | tail -n 3 || { say "the LLM endpoint does not answer: the LLM half of f cannot pass"; ffail=1; }
e2e f_llm --command "check the corridor" --emu-reset --fault scan_stale --fault-car "$LIDAR" --clear-faults-after
expect_fail "LLM run judged as fallback" "$PY" "$HERE/a4_checks.py" judge-stale "$OUT/f_llm.json" --source fallback || ffail=1
run "$PY" "$HERE/a4_checks.py" judge-stale "$OUT/f_llm.json" --source llm || ffail=1
hive_down
say "restarting the fleet with HIVE_AGENT_LLM_API_KEY removed (empty in the environment wins over .env)"
export HIVE_AGENT_LLM_API_KEY=""
hive_up nokey || ffail=1
e2e f_fallback --command "check the corridor" --emu-reset --fault scan_stale --fault-car "$LIDAR" --clear-faults-after
expect_fail "fallback run judged as LLM" "$PY" "$HERE/a4_checks.py" judge-stale "$OUT/f_fallback.json" --source llm || ffail=1
run "$PY" "$HERE/a4_checks.py" judge-stale "$OUT/f_fallback.json" --source fallback || ffail=1
unset HIVE_AGENT_LLM_API_KEY
[ $ffail -eq 0 ] && pass f || fail f "stale recovery"
hive_down

# ---------------------------------------------------------------------------------------------- end
say "===== isolation and nothing left running"
run bash "$HERE/check_isolation.sh" >"$OUT/isolation.txt" 2>&1; tail -n 1 "$OUT/isolation.txt"
RULE7='(camera|lidar|gripper)_01'
echo "\$ git grep --untracked -nE \"$RULE7\" -- hive_agent/hive_agent"
git -C "$ROOT" grep --untracked -nE "$RULE7" -- hive_agent/hive_agent | tee "$OUT/rule7.txt"
for port in 8788 8790 9090 9091 9092 9093; do port_listening "$port" && say "port $port still listens"; done
verdict=PASS
[ -s "$OUT/rule7.txt" ] && { say "rule 7: a car id in hive_agent/hive_agent"; verdict=FAIL; }
for item in a b c d e f; do
  say "item $item: ${VERDICT[$item]:-NOT RUN}"
  [ "${VERDICT[$item]:-}" = PASS ] || verdict=FAIL
done
grep -q "ISOLATION: PASS" "$OUT/isolation.txt" || verdict=FAIL
say "raw output: $OUT/selfcheck.log"
echo "A4 SELF-CHECK: $verdict"
[ "$verdict" = PASS ]
