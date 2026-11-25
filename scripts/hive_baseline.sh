#!/usr/bin/env bash
# Hive-side baseline gate (hive docs/delivery-b-agenticros.md, "Run it").
#
# Starts Hive's fake fleet (+ rosbridge :9090, Hive domain 77), runs hive's bridge/check.mjs against it,
# requires every check to pass on the patched @corebrum/core built from the pinned Synapse commit,
# then stops the fake fleet and proves no execute_skill action server is left in the Hive domain.
#
# The fake fleet is Hive's stand-in for our agents. It must never run next to agents (duplicate
# /<id>/execute_skill servers), so this script refuses to start when any execute_skill server
# already exists, and it always stops what it started.
#
#   scripts/hive_baseline.sh
# Env: HIVE_CORE_DIR (default ~/.hive-bridge/core), HIVE_SIM_TIME_SCALE (default 0.25)
#
# check.mjs exits 0 even when checks fail, so the verdict here comes from its JSON report.
# Everything this prints is fake-fleet output. It is not hardware and not an agent.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/pins.sh
source "$HERE/pins.sh"

CORE_DIR="${HIVE_CORE_DIR:-$HOME/.hive-bridge/core}"
TIME_SCALE="${HIVE_SIM_TIME_SCALE:-0.25}"
PORT=9090
OUT="$AGENT/runs/baseline/$(date +%Y%m%dT%H%M%S)"
mkdir -p "$OUT"

say() { echo "[baseline] $*"; }
verdict() { echo "HIVE BASELINE: $1"; }

# --- environment: Hive domain, local machine only -----------------------------------------------
set +u
source /opt/ros/jazzy/setup.bash
if [ ! -f "$HIVE_WS/install/setup.bash" ]; then
  say "no $HIVE_WS/install/setup.bash: run scripts/build_ws.sh hive first"; verdict "FAIL"; exit 1
fi
source "$HIVE_WS/install/setup.bash"
if ! command -v node >/dev/null 2>&1 && [ -s "$HOME/.nvm/nvm.sh" ]; then source "$HOME/.nvm/nvm.sh"; fi
set -u
export ROS_DOMAIN_ID="$HIVE_DOMAIN_ID"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset ROS_STATIC_PEERS ROS_LOCALHOST_ONLY

if ! command -v node >/dev/null 2>&1; then say "node not found"; verdict "FAIL"; exit 1; fi

# Two independent views of the graph. Both FAIL LOUDLY (status 2) when the query itself errors:
# an empty answer must only ever mean "no servers", never "the command did not run".
#   servers_daemon: `ros2 action list` (Jazzy: always through the ros2 daemon of this domain)
#   servers_direct: direct discovery without the daemon; an action server owns <name>/_action/status
#
# Every ros2 CLI call is bounded with `timeout`. On the laptop (WSL2 mirrored networking) a connect
# to a closed localhost port is dropped instead of refused, so `ros2 action list`, `ros2 daemon
# status` and `ros2 daemon stop` hang for minutes when no daemon runs. `ros2 daemon start` does
# not probe (it binds), so the daemon is always started before it is used. See KNOWN_FLAKES.md.
CLI_TIMEOUT=30
action_list() { timeout "$CLI_TIMEOUT" ros2 action list; }
servers_daemon() {
  local out
  out="$(action_list 2>&1)" || { echo "[baseline] 'ros2 action list' failed or timed out: $(tail -1 <<<"$out")" >&2; return 2; }
  grep -E '/execute_skill$' <<<"$out" || true
}
servers_direct() {
  local out
  out="$(timeout "$CLI_TIMEOUT" ros2 topic list --no-daemon --spin-time 3 --include-hidden-topics 2>&1)" \
    || { echo "[baseline] 'ros2 topic list --no-daemon' failed or timed out: $(tail -1 <<<"$out")" >&2; return 2; }
  grep -E '/execute_skill/_action/status$' <<<"$out" || true
}
# A daemon left by another shell may carry other settings (RMW, discovery range): replace it.
# start (no-op when one runs) -> stop (safe: one is running) -> start (fresh, this environment).
daemon_restart() {
  timeout "$CLI_TIMEOUT" ros2 daemon start >/dev/null 2>&1 || return 2
  timeout "$CLI_TIMEOUT" ros2 daemon stop  >/dev/null 2>&1 || return 2
  timeout "$CLI_TIMEOUT" ros2 daemon start >/dev/null 2>&1 || return 2
}
graph_broken() { say "cannot query the ROS graph; an empty list would prove nothing"; verdict "FAIL"; exit 1; }
port_listening() { ss -ltn 2>/dev/null | grep -qE "[:.]$PORT[[:space:]]"; }

FLEET_PGID=""
stop_fleet() {
  [ -n "$FLEET_PGID" ] || return 0
  local sig
  for sig in INT TERM KILL; do
    kill -0 -- "-$FLEET_PGID" 2>/dev/null || break
    kill "-$sig" -- "-$FLEET_PGID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 -- "-$FLEET_PGID" 2>/dev/null || break
      sleep 0.5
    done
  done
  FLEET_PGID=""
}
# The ros2 daemon of the Hive domain is left running on exit: without it the next ros2 CLI call on
# the laptop would hang (see above).
trap stop_fleet EXIT

# --- 1. refuse to start next to anything that already serves execute_skill -----------------------
profile="$(python3 "$HERE/fleet.py" profile 2>&1)" || { say "fleet profile not resolvable: $profile"; verdict "FAIL"; exit 1; }
say "profile HIVE_FLEET=$profile  domain $ROS_DOMAIN_ID  core $CORE_DIR"
existing="$(servers_direct)" || graph_broken
daemon_restart || graph_broken             # fresh daemon with this environment; warm before the fleet starts
if [ -n "$existing" ]; then
  say "REFUSED: execute_skill servers already exist in domain $ROS_DOMAIN_ID (agents or another fake fleet running):"
  echo "$existing"
  verdict "FAIL"; exit 1
fi
if port_listening; then
  say "REFUSED: port $PORT is already in use"; verdict "FAIL"; exit 1
fi

# --- 2. start the fake fleet ----------------------------------------------------------------------
say "starting fake fleet: HIVE_SIM_TIME_SCALE=$TIME_SCALE bash ros/run_fake_fleet.sh  (log: $OUT/fake_fleet.log)"
HIVE_ROS_WS="$HIVE_WS" HIVE_SIM_TIME_SCALE="$TIME_SCALE" \
  setsid bash "$HIVE/ros/run_fake_fleet.sh" >"$OUT/fake_fleet.log" 2>&1 &
FLEET_PGID=$!

ready=0
for _ in $(seq 1 30); do
  seen="$(servers_daemon)" || graph_broken
  if port_listening && [ "$(grep -c . <<<"$seen")" -ge 3 ]; then ready=1; break; fi
  kill -0 -- "-$FLEET_PGID" 2>/dev/null || break
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  say "fake fleet did not come up (rosbridge :$PORT + 3 execute_skill servers). Last log lines:"
  tail -15 "$OUT/fake_fleet.log"
  verdict "FAIL"; exit 1
fi
# Positive control: the same command that must come back empty after the stop sees the servers now.
say "fake fleet up. \$ ROS_DOMAIN_ID=$ROS_DOMAIN_ID ros2 action list"
action_list || graph_broken

# --- 3. the compatibility check -------------------------------------------------------------------
say "node bridge/check.mjs --json $OUT/check.json"
HIVE_CORE_DIR="$CORE_DIR" node "$HIVE/bridge/check.mjs" --json "$OUT/check.json" 2>&1 | tee "$OUT/check.log"
check_exit=${PIPESTATUS[0]}

# --- 4. stop the fake fleet, prove it is gone -----------------------------------------------------
say "stopping fake fleet"
stop_fleet
gone=0
for _ in $(seq 1 20); do
  left_daemon="$(servers_daemon)" || graph_broken
  left_direct="$(servers_direct)" || graph_broken
  if ! port_listening && [ -z "$left_daemon" ] && [ -z "$left_direct" ]; then gone=1; break; fi
  sleep 1
done
say "after stop. \$ ROS_DOMAIN_ID=$ROS_DOMAIN_ID ros2 action list   (nothing between the markers = no action servers)"
echo "--- begin action list"
action_list || graph_broken
echo "--- end action list"
say "after stop: direct discovery, execute_skill status topics: $(grep -c . <<<"$left_direct")"
say "after stop: fake fleet processes: $(pgrep -fc 'hive_fake_robots/fake_fleet|rosbridge_websocket|rosapi_node' || true)"

# --- 5. verdict from the JSON report --------------------------------------------------------------
fail=0
if [ "$check_exit" -ne 0 ]; then say "check.mjs exited $check_exit"; fail=1; fi
if [ "$gone" -ne 1 ]; then say "fake fleet still present after stop (port $PORT or execute_skill servers)"; fail=1; fi
if [ ! -s "$OUT/check.json" ]; then
  say "no JSON report written"; fail=1
else
  python3 - "$OUT/check.json" "$SYNAPSE_COMMIT" "$HIVE/bridge/patches" <<'PY' || fail=1
import json, os, sys
report, pin, patch_dir = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
results = report.get("results", [])
passed = [r for r in results if r.get("pass") is True]
problems = []
if len(results) != 8:
    problems.append(f"expected 8 checks, report has {len(results)}")
for r in results:
    if r.get("pass") is not True:
        problems.append(f"check failed: {r.get('name')}")
patch = report.get("patch")
if not patch or patch == "none":
    problems.append(f"core is not patched (patch={patch!r})")
elif not os.path.isfile(os.path.join(patch_dir, patch)):
    problems.append(f"core patch {patch!r} is not a patch in {patch_dir}")
if report.get("synapse_commit") != pin:
    problems.append(f"core built from synapse {report.get('synapse_commit')}, pinned {pin}")
print(f"[baseline] check.mjs {len(passed)}/{len(results)} passed, core {report.get('core_version')}, "
      f"synapse {report.get('synapse_commit')}, patch {patch}")
for p in problems:
    print(f"[baseline] PROBLEM: {p}")
sys.exit(1 if problems else 0)
PY
fi

if [ "$fail" -ne 0 ]; then verdict "FAIL"; exit 1; fi
patch_used="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("patch"))' "$OUT/check.json")"
verdict "PASS (fake fleet, core patch $patch_used; evidence in $OUT)"
