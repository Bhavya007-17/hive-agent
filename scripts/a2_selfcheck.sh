#!/usr/bin/env bash
# The Phase A2 laptop self-check, items a to g, every judge first on a deliberately bad case.
# Emulated cars (not hardware). Starts and stops the fleet, the Hive bridge and the Executive itself.
#
#   scripts/a2_selfcheck.sh
#
# a  body + acceptance tests; anchored mutants of the loader and the acceptance code must each fail them
# b  `ros2 action info /<id>/execute_skill` in the Hive domain: 0 servers before the fleet (bad case), then 1 each
# c  check_real.mjs through the Hive AgenticROS bridge: FAIL against a fleet without --conformance, then 8/8
#    (and 8/8 through the core transport, as check.mjs runs)
# d  check_real.mjs --rejections: FAIL without --conformance, then every code and its fleet_control rejection
# e  SIGKILL of an instance during conformance_hold(hang): a decoy pid first (FAIL), then the instance:
#    supervisor marks it unavailable, the bridge reports uncertain
# f  the Executive: HIVE_GATEWAY=fake first (FAIL), then synapse with lidar's scan stopped by an emulator fault:
#    GET /api/exec/state shows the agents' health/availability (lidar not_ready), no battery TypeError in its log
# g  the rule-7 grep on a copy with a planted car id (FAIL), then on the repo (empty); scripts/check_isolation.sh
#
# Raw output: runs/selfcheck/a2/<timestamp>/selfcheck.log. Last line: A2 SELF-CHECK: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
HIVE="${HIVE:-$HOME/hive_ws/src/hive}"
OUT="$ROOT/runs/selfcheck/a2/$(date -u +%Y%m%dT%H%M%S)"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
say() { echo "[a2] $*"; }
run() { echo "\$ $*"; "$@"; }
declare -A VERDICT
pass() { VERDICT[$1]=PASS; say "ITEM $1: PASS"; }
fail() { VERDICT[$1]=FAIL; say "ITEM $1: FAIL - $2"; }
expect_fail() {  # name, command...: the bad case must be refused
  local name="$1"; shift
  if "$@"; then say "BAD CASE NOT REFUSED: $name"; return 1; fi
  say "bad case refused as it must be: $name"; return 0
}
BG=""
cleanup() {
  local entry
  for entry in $BG; do kill -TERM -- "-$entry" 2>/dev/null; done
  sleep 1
  for entry in $BG; do kill -KILL -- "-$entry" 2>/dev/null; done
  BG=""
  bash "$HERE/fleet_down.sh" >/dev/null 2>&1
}
trap cleanup EXIT
port_listening() { ss -ltn 2>/dev/null | grep -qE "[:.]$1[[:space:]]"; }

say "profile: $(python3 "$HERE/fleet_probe.py" plan | head -1)"
[ "$(python3 "$HERE/fleet_probe.py" plan | head -1)" = "FLEET_PROFILE=laptop" ] \
  || { say "this is the LAPTOP self-check; items h and i (desktop) belong to Phase D"; echo "A2 SELF-CHECK: FAIL"; exit 1; }
say "commit: $(git -C "$ROOT" rev-parse --short HEAD)  tree: $(git -C "$ROOT" status --short | wc -l) changed path(s)"
git -C "$ROOT" status --short

# ROS environment of the Hive domain (CycloneDDS, LOCALHOST), as fleet_up.sh uses it
source "$HERE/ros_local_env.sh"
set +u; source "$HOME/hive_ws/install/setup.bash"; set -u
export ROS_DOMAIN_ID=77
export PATH="$ROOT/.venv/bin:$PATH"
command -v node >/dev/null 2>&1 || source "$HOME/.nvm/nvm.sh" >/dev/null
# robot ids and roles come from the fleet file and the bodies, never from literals here
echo "\$ python scripts/a1_checks.py roles"
"$PY" "$HERE/a1_checks.py" roles | tee "$OUT/roles.txt"
role() { sed -n "s/^role $1 \([a-z0-9_]*\)$/\1/p" "$OUT/roles.txt"; }
CAM="$(role camera)"; LIDAR="$(role lidar)"; GRIP="$(role gripper)"
# the three role cars only, as a6/a7 start them: the Executive's robot vocabulary has no sim robot (PROGRESS A5)
# and fleet_up.sh fails a sim robot without its Gazebo
ROBOTS="$(python3 "$HERE/fleet_probe.py" plan --robots "$CAM" "$LIDAR" "$GRIP" | sed -n 's/^FLEET_ROBOTS="\(.*\)"$/\1/p')"
FLEET_ARGS=(--robot "$CAM" --robot "$LIDAR" --robot "$GRIP")
[ -n "$ROBOTS" ] && [ -n "$CAM" ] && [ -n "$LIDAR" ] && [ -n "$GRIP" ] \
  || { say "robots or roles not resolved"; echo "A2 SELF-CHECK: FAIL"; exit 1; }
export CHECK_ROBOTS="$CAM,$LIDAR,$GRIP"
ROBOT_LIST="$(tr ' ' ',' <<<"$ROBOTS")"

action_info() {  # dir: one `ros2 action info` file per robot
  local dir="$1" rid
  mkdir -p "$dir"
  timeout 20 ros2 daemon start >/dev/null 2>&1
  for rid in $ROBOTS; do
    echo "\$ ros2 action info /$rid/execute_skill"
    timeout 60 ros2 action info "/$rid/execute_skill" | tee "$dir/$rid.txt"
  done
  "$PY" "$HERE/a2_checks.py" action-info $(for rid in $ROBOTS; do echo "$rid=$dir/$rid.txt"; done)
}
start_bridge() {
  port_listening 8790 && { say "port 8790 already listens"; return 1; }
  ROSBRIDGE_URL=ws://127.0.0.1:9090 HIVE_BRIDGE_PORT=8790 setsid node "$HIVE/bridge/server.mjs" >"$OUT/bridge_$1.log" 2>&1 &
  BG="$BG $!"
  for _ in $(seq 1 60); do port_listening 8790 && return 0; sleep 0.25; done
  say "the bridge did not listen"; return 1
}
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
fleet_pid() { sed -n 's/^FLEET_PIDS="\(.*\)"$/\1/p' "$ROOT/runs/fleet/current.env" | tr ' ' '\n' | sed -n "s/^$1://p"; }

# ---------------------------------------------------------------------------------------------- a
say "===== a. body and acceptance tests, each shown failing first"
if bash "$HERE/a2_mutants.sh" "$OUT/mutants"; then pass a; else fail a "see the mutant table"; fi

# ---------------------------------------------------------------------------------------------- b
say "===== b. one execute_skill server per robot in domain 77"
bfail=0
expect_fail "no fleet: 0 servers" action_info "$OUT/b_before" || bfail=1
run bash "$HERE/fleet_up.sh" "${FLEET_ARGS[@]}" || { fail b "fleet_up (no --conformance)"; bfail=2; }
if [ $bfail -ne 2 ]; then
  action_info "$OUT/b_up" || bfail=1
  [ $bfail -eq 0 ] && pass b || fail b "server counts"
fi

# ---------------------------------------------------------------------------------- c, d bad cases
say "===== c/d bad case: the fleet runs WITHOUT --conformance, so conformance_hold is unsupported"
cfail=0; dfail=0
if [ $bfail -ne 2 ]; then
  start_bridge nocon || cfail=1
  expect_fail "check_real via bridge without conformance" node "$HERE/check_real.mjs" --via bridge --json "$OUT/c_bad.json" || cfail=1
  expect_fail "check_real --rejections without conformance" node "$HERE/check_real.mjs" --rejections --json "$OUT/d_bad.json" || dfail=1
  stop_bg
fi
run bash "$HERE/fleet_down.sh"
run bash "$HERE/fleet_up.sh" --conformance "${FLEET_ARGS[@]}" || { cfail=2; dfail=2; }

# ---------------------------------------------------------------------------------------------- c
say "===== c. check_real.mjs through the AgenticROS bridge"
if [ $cfail -ne 2 ]; then
  start_bridge c || cfail=1
  run node "$HERE/check_real.mjs" --via bridge --json "$OUT/c_bridge.json" || cfail=1
  run node "$HERE/check_real.mjs" --via core --json "$OUT/c_core.json" || cfail=1
fi
[ $cfail -eq 0 ] && pass c || fail c "check_real"

# ---------------------------------------------------------------------------------------------- d
say "===== d. rejection codes, each retrievable through fleet_control rejection"
if [ $dfail -ne 2 ]; then
  run node "$HERE/check_real.mjs" --rejections --json "$OUT/d.json" || dfail=1
fi
[ $dfail -eq 0 ] && pass d || fail d "rejections"

# ---------------------------------------------------------------------------------------------- e
say "===== e. an instance killed during conformance_hold(hang)"
efail=0
if [ $cfail -ne 2 ]; then
  setsid sleep 600 >/dev/null 2>&1 &
  decoy=$!
  expect_fail "decoy pid (not the instance)" node "$HERE/check_real.mjs" --kill "$LIDAR" --pid "$decoy" --json "$OUT/e_bad.json" || efail=1
  kill "$decoy" 2>/dev/null
  pid="$(fleet_pid "$LIDAR")"
  say "$LIDAR instance pid: $pid ($(ps -o args= -p "$pid" | cut -c1-120))"
  run node "$HERE/check_real.mjs" --kill "$LIDAR" --pid "$pid" --json "$OUT/e.json" || efail=1
  run python3 "$HERE/fleet_probe.py" status | tee "$OUT/e_status_after.json" | head -40
else
  efail=1
fi
[ $efail -eq 0 ] && pass e || fail e "kill check"
stop_bg
run bash "$HERE/fleet_down.sh"

# ---------------------------------------------------------------------------------------------- f
say "===== f. the Executive over HIVE_GATEWAY=synapse"
ffail=0
exec_up() {  # gateway, label
  port_listening 8788 && { say "port 8788 already listens"; return 1; }
  # shellcheck disable=SC2016
  HIVE_AGENT_ROOT="$ROOT" HIVE_GATEWAY="$1" HIVE_DEFAULT_PLANNER=baseline HIVE_EXEC_PORT=8788 \
    setsid bash -c 'cd "$1" && exec "$2" -m hive_exec' _ "$HIVE/backend" "$PY" >"$OUT/executive_$2.log" 2>&1 &
  BG="$BG $!"
  for _ in $(seq 1 120); do
    curl -s --max-time 2 http://127.0.0.1:8788/api/exec/health >/dev/null 2>&1 && return 0; sleep 0.5
  done
  say "the Executive did not answer"; return 1
}
exec_state() {  # label
  curl -s --max-time 5 http://127.0.0.1:8788/api/exec/state >"$OUT/state_$1.json"
  python3 "$HERE/fleet_probe.py" status >"$OUT/fleet_status_$1.json"
  "$PY" -c 'import json,sys; s=json.load(open(sys.argv[1])); print(json.dumps({"run_id": s["run_id"], "gateway": s["gateway"], "robots": [r["state"] for r in s["robots"]]}, indent=1))' "$OUT/state_$1.json"
}
# the Executive and the bridge run from the pinned Hive checkout on the v2-patched core (A9), or not at all
if HIVE="$HIVE" run "$PY" "$HERE/hive_pin_check.py"; then
  run bash "$HERE/fleet_up.sh" --conformance "${FLEET_ARGS[@]}" || ffail=2
else
  ffail=2
fi
if [ $ffail -ne 2 ]; then
  exec_up fake fake || ffail=1
  exec_state fake
  expect_fail "Executive on the fake gateway" "$PY" "$HERE/a2_checks.py" exec-state --state "$OUT/state_fake.json" \
    --fleet "$OUT/fleet_status_fake.json" --log "$OUT/executive_fake.log" --robots "$ROBOT_LIST" || ffail=1
  stop_bg
  run "$PY" "$HERE/emu_ctl.py" fault scan_stale --car "$LIDAR" --duration 120
  for _ in $(seq 1 40); do
    python3 "$HERE/fleet_probe.py" status | grep -q '"health": "not_ready: sensor lidar' && break; sleep 0.5
  done
  start_bridge f || ffail=1
  exec_up synapse synapse || ffail=1
  sleep 2
  exec_state synapse
  run "$PY" "$HERE/a2_checks.py" exec-state --state "$OUT/state_synapse.json" --fleet "$OUT/fleet_status_synapse.json" \
    --log "$OUT/executive_synapse.log" --robots "$ROBOT_LIST" --health "$LIDAR=not_ready: sensor lidar" \
    || ffail=1
  echo "\$ grep -c TypeError executive_synapse.log"; grep -c TypeError "$OUT/executive_synapse.log"
  stop_bg
  run "$PY" "$HERE/emu_ctl.py" clear-faults
fi
[ $ffail -eq 0 ] && pass f || fail f "Executive state"
run bash "$HERE/fleet_down.sh"

# ---------------------------------------------------------------------------------------------- g
say "===== g. the rule-7 grep"
gfail=0
tmp="$(mktemp -d)"; mkdir -p "$tmp/hive_agent"
cp -r "$ROOT/hive_agent/hive_agent" "$tmp/hive_agent/"
echo "PLANTED = '$LIDAR'" >>"$tmp/hive_agent/hive_agent/core/skills.py"
# the rule-7 pattern, spelled so that check_isolation.sh rule 4 can judge this file too
RULE7='(camera|lidar|gripper)_01'
(cd "$tmp" && git init -q && git add -A && git grep -nE "$RULE7" -- hive_agent/hive_agent) >"$OUT/g_bad.txt"
expect_fail "a planted car id" "$PY" "$HERE/a2_checks.py" grep-empty "$OUT/g_bad.txt" || gfail=1
rm -rf "$tmp"
echo "\$ git grep -nE \"$RULE7\" -- hive_agent/hive_agent"
git -C "$ROOT" grep -nE "$RULE7" -- hive_agent/hive_agent | tee "$OUT/g.txt"
"$PY" "$HERE/a2_checks.py" grep-empty "$OUT/g.txt" || gfail=1
run bash "$HERE/check_isolation.sh" >"$OUT/g_isolation.txt" 2>&1 || gfail=1
tail -n 3 "$OUT/g_isolation.txt"
[ $gfail -eq 0 ] && pass g || fail g "grep"

# ---------------------------------------------------------------------------------------------- end
say "===== nothing left running"
python3 "$HERE/fleet_probe.py" servers $ROBOTS --expect 0
for port in 8788 8790 9090 9091 9092 9093; do port_listening "$port" && say "port $port still listens"; done
verdict=PASS
for item in a b c d e f g; do
  say "item $item: ${VERDICT[$item]:-NOT RUN}"
  [ "${VERDICT[$item]:-}" = PASS ] || verdict=FAIL
done
say "raw output: $OUT/selfcheck.log"
echo "A2 SELF-CHECK: $verdict"
[ "$verdict" = PASS ]
