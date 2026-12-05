#!/usr/bin/env bash
# Start the agent fleet of the active profile (HIVE_FLEET): the cars' side, then the Hive side.
#
#   scripts/fleet_up.sh [--conformance] [--robot ID]...
#
#   laptop:  scripts/emulators_up.sh (emulated cars + their rosbridges 9091-9093, not hardware)
#   desktop: scripts/car_bridges_up.sh (one rosbridge per real car on this machine, 127.0.0.1:9091-9093, in the
#            car's domain; each car's AgenticROS server dials it)
#   both:    scripts/car_stack_up.sh (one cmd guard per car), the AgenticROS configs checked
#            (scripts/gen_agenticros_config.py --check), then in the Hive domain (LOCALHOST, CycloneDDS as
#            scripts/ros_local_env.sh sets it): rosbridge on 127.0.0.1:9090, the fleet supervisor
#            (/hive/fleet_control) and one instance per robot (each spawns its car's AgenticROS server).
#   --conformance  the instances serve conformance_hold (transport checks with nothing moving).
#   --robot ID     start only the named robots (repeat it; scripts/fleet_probe.py plan --robots refuses a name the
#                  fleet file does not have or a name given twice). Without it the whole fleet starts: a robot is
#                  never left out silently, so a sim robot without its Gazebo (scripts/sim_up.sh) fails the run.
#
# The instances and the supervisor are the executables `ros2 run hive_agent instance|fleet_supervisor` runs,
# started directly (no ros2 run wrapper process, so the recorded pid and signals reach the agent) with the repo's
# .venv first on PATH (mcp lives there). The installed hive_agent must match the source tree; when it does not,
# scripts/build_ws.sh agent rebuilds it first. Refused when a fleet it started is alive, when port 9090 listens,
# or when any /<robot>/execute_skill server already exists in the Hive domain (rule 10: no hive_fake_robots next
# to agents). UP only when every robot is available in /hive/fleet_control status and every describe reports no
# health problem; otherwise the logs' tails are printed and everything started here is stopped.
#
# State: runs/fleet/<timestamp>/ (logs) and runs/fleet/current.env (read by scripts/fleet_down.sh).
# Last line: FLEET: UP or FLEET: FAIL. Exit status: 0 up, 1 fail, 2 usage.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
HIVE_WS="${HIVE_WS:-$HOME/hive_ws}"
STATE_DIR="$ROOT/runs/fleet"
CURRENT="$STATE_DIR/current.env"
READY_TIMEOUT_S="${FLEET_READY_TIMEOUT_S:-90}"
say() { echo "[fleet] $*"; }

usage() { echo "usage: fleet_up.sh [--conformance] [--robot ID]..." >&2; exit 2; }
CONFORMANCE=()
SELECTED=()
while [ $# -gt 0 ]; do
  case "$1" in
    --conformance) CONFORMANCE=(--conformance); shift ;;
    --robot) [ $# -ge 2 ] || usage; SELECTED+=("$2"); shift 2 ;;
    *) usage ;;
  esac
done

STARTED=""
CARS_STARTED=0
EMUS_STARTED=0
BRIDGES_STARTED=0
fail() {
  say "FAIL: $*"
  for f in "${RUN_DIR:-/nonexistent}"/*.log; do
    [ -f "$f" ] && { say "--- tail $f"; tail -n 15 "$f"; }
  done
  stop_started
  echo "FLEET: FAIL"
  exit 1
}
stop_started() {
  local entry pgid sig
  for entry in $STARTED; do
    pgid="${entry%%:*}"
    # right after `setsid ... &` a live child may not have made its process group yet: wait for it (2 s at most)
    for _ in $(seq 1 20); do
      kill -0 -- "-$pgid" 2>/dev/null && break
      kill -0 "$pgid" 2>/dev/null || break
      sleep 0.1
    done
    for sig in TERM KILL; do
      kill -0 -- "-$pgid" 2>/dev/null || break
      kill "-$sig" -- "-$pgid" 2>/dev/null || true
      for _ in $(seq 1 60); do kill -0 -- "-$pgid" 2>/dev/null || break; sleep 0.25; done
    done
  done
  [ "$CARS_STARTED" -eq 1 ] && bash "$HERE/car_stack_down.sh" >/dev/null 2>&1
  [ "$BRIDGES_STARTED" -eq 1 ] && bash "$HERE/car_bridges_down.sh" >/dev/null 2>&1
  [ "$EMUS_STARTED" -eq 1 ] && bash "$HERE/emulators_down.sh" >/dev/null 2>&1
}
port_listening() { ss -ltn 2>/dev/null | grep -qE "[:.]$1[[:space:]]"; }

# --- 1. plan -----------------------------------------------------------------------------------------
PLAN_ARGS=()
[ ${#SELECTED[@]} -eq 0 ] || PLAN_ARGS=(--robots "${SELECTED[@]}")
lines="$(python3 "$HERE/fleet_probe.py" plan "${PLAN_ARGS[@]}" 2>&1)" || { say "$lines"; echo "FLEET: FAIL"; exit 1; }
FLEET_PROFILE="" HIVE_DOMAIN_ID="" FLEET_ROBOTS=""
while IFS= read -r line; do
  case "$line" in
    FLEET_PROFILE=laptop|FLEET_PROFILE=desktop) FLEET_PROFILE="${line#*=}" ;;
    HIVE_DOMAIN_ID=[0-9]*) HIVE_DOMAIN_ID="${line#*=}" ;;
    FLEET_ROBOTS=\"*\") FLEET_ROBOTS="${line#*=}"; FLEET_ROBOTS="${FLEET_ROBOTS//\"/}" ;;
    *) say "unexpected plan line: $line"; echo "FLEET: FAIL"; exit 1 ;;
  esac
done <<<"$lines"
[[ "$FLEET_ROBOTS" =~ ^[a-z0-9_\ ]+$ ]] || { say "no robots in the plan"; echo "FLEET: FAIL"; exit 1; }
say "profile: $FLEET_PROFILE  hive domain: $HIVE_DOMAIN_ID  robots: $FLEET_ROBOTS  conformance: ${CONFORMANCE[*]:-off}"

if [ -f "$CURRENT" ]; then
  groups="$(sed -n 's/^FLEET_GROUPS="\([0-9a-z_: ]*\)"$/\1/p' "$CURRENT")"
  for entry in $groups; do
    if kill -0 -- "-${entry%%:*}" 2>/dev/null; then
      say "REFUSED: a fleet started earlier is alive (group ${entry}); run scripts/fleet_down.sh"; echo "FLEET: FAIL"; exit 1
    fi
  done
fi
port_listening 9090 && { say "REFUSED: port 9090 already listens (another Hive rosbridge)"; echo "FLEET: FAIL"; exit 1; }

# --- 2. the installed hive_agent matches the source ---------------------------------------------------
installed="$HIVE_WS/install/hive_agent/lib/python3.12/site-packages/hive_agent"
src_digest() { (cd "$1" && find . -name '*.py' -not -path '*/__pycache__/*' | LC_ALL=C sort | xargs sha256sum) | sha256sum | cut -c1-16; }
stale() { [ ! -d "$installed" ] || [ ! -x "$HIVE_WS/install/hive_agent/lib/hive_agent/instance" ] \
          || [ "$(src_digest "$ROOT/hive_agent/hive_agent")" != "$(src_digest "$installed")" ]; }
if stale; then
  say "installed hive_agent differs from the source: scripts/build_ws.sh agent"
  (unset VIRTUAL_ENV; bash "$HERE/build_ws.sh" agent) >"$STATE_DIR.build.log" 2>&1 \
    || { tail -n 20 "$STATE_DIR.build.log"; say "build failed"; echo "FLEET: FAIL"; exit 1; }
  stale && { say "installed hive_agent still differs after the build"; echo "FLEET: FAIL"; exit 1; }
fi
say "installed hive_agent matches the source ($(src_digest "$ROOT/hive_agent/hive_agent"))"

# --- 3. the Hive domain environment; nothing of ours may serve execute_skill there yet ---------------
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
set +u; source "$HIVE_WS/install/setup.bash"; set -u
export ROS_DOMAIN_ID="$HIVE_DOMAIN_ID"
export PATH="$ROOT/.venv/bin:$PATH"
command -v node >/dev/null 2>&1 || { [ -s "$HOME/.nvm/nvm.sh" ] && source "$HOME/.nvm/nvm.sh" >/dev/null; }
command -v node >/dev/null 2>&1 || { say "node is not on PATH (the AgenticROS servers need it)"; echo "FLEET: FAIL"; exit 1; }
# shellcheck disable=SC2086
python3 "$HERE/fleet_probe.py" servers $FLEET_ROBOTS --expect 0 | sed 's/^/[fleet]   /' \
  || { say "REFUSED: an execute_skill server already exists in domain $HIVE_DOMAIN_ID (hive_fake_robots?)"; echo "FLEET: FAIL"; exit 1; }

RUN_DIR="$STATE_DIR/$(date -u +%Y%m%dT%H%M%S)"
mkdir -p "$RUN_DIR"

# --- 4. the cars' side ---------------------------------------------------------------------------------
CAR_ARGS=()
[ ${#SELECTED[@]} -eq 0 ] || for rid in $FLEET_ROBOTS; do CAR_ARGS+=(--robot "$rid"); done
if [ "$FLEET_PROFILE" = laptop ]; then
  (bash "$HERE/emulators_up.sh") >"$RUN_DIR/emulators_up.log" 2>&1; rc=$?
  EMUS_STARTED=1
  [ $rc -eq 0 ] || fail "emulators_up.sh: $(tail -n 1 "$RUN_DIR/emulators_up.log")"
  say "emulators: $(tail -n 1 "$RUN_DIR/emulators_up.log")"
else
  # desktop only: the real cars' rosbridges, before the guards (UP proves each car's own cmd topic is seen)
  (bash "$HERE/car_bridges_up.sh" "${CAR_ARGS[@]}") >"$RUN_DIR/car_bridges_up.log" 2>&1; rc=$?
  BRIDGES_STARTED=1
  [ $rc -eq 0 ] || fail "car_bridges_up.sh: $(tail -n 1 "$RUN_DIR/car_bridges_up.log")"
  say "car bridges: $(tail -n 1 "$RUN_DIR/car_bridges_up.log")"
fi
(bash "$HERE/car_stack_up.sh" "${CAR_ARGS[@]}") >"$RUN_DIR/car_stack_up.log" 2>&1; rc=$?
CARS_STARTED=1
[ $rc -eq 0 ] || fail "car_stack_up.sh: $(tail -n 1 "$RUN_DIR/car_stack_up.log")"
say "car stack: $(tail -n 1 "$RUN_DIR/car_stack_up.log")"
"$PY" "$HERE/gen_agenticros_config.py" --check "${CAR_ARGS[@]}" >"$RUN_DIR/config_check.log" 2>&1 \
  || fail "gen_agenticros_config.py --check: $(tail -n 1 "$RUN_DIR/config_check.log")"
say "configs: $(tail -n 1 "$RUN_DIR/config_check.log")"

# --- 5. the Hive side ----------------------------------------------------------------------------------
LIB="$HIVE_WS/install/hive_agent/lib/hive_agent"
say "starting rosbridge ws://127.0.0.1:9090 in domain $HIVE_DOMAIN_ID"
setsid ros2 launch rosbridge_server rosbridge_websocket_launch.xml port:=9090 address:=127.0.0.1 \
  >"$RUN_DIR/rosbridge_hive.log" 2>&1 &
STARTED="$!:rosbridge"
robot_args=()
for rid in $FLEET_ROBOTS; do robot_args+=(--robot "$rid"); done
# the fleet report's agent_commit: HEAD, marked -dirty when a tracked file differs from it
AGENT_COMMIT="$(git -C "$ROOT" rev-parse --short=7 HEAD 2>/dev/null)" || fail "no git HEAD in $ROOT for agent_commit"
[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null)" ] || AGENT_COMMIT="$AGENT_COMMIT-dirty"
say "starting the fleet supervisor (profile $FLEET_PROFILE, agent commit $AGENT_COMMIT)"
setsid "$LIB/fleet_supervisor" --profile "$FLEET_PROFILE" --agent-commit "$AGENT_COMMIT" "${robot_args[@]}" \
  >"$RUN_DIR/supervisor.log" 2>&1 &
STARTED="$STARTED $!:supervisor"
PIDS=""
for rid in $FLEET_ROBOTS; do
  say "starting instance $rid (log: $RUN_DIR/instance_$rid.log)"
  HIVE_FLEET="$FLEET_PROFILE" setsid "$LIB/instance" --robot "$rid" --root "$ROOT" --log-dir "$RUN_DIR" \
    "${CONFORMANCE[@]}" >"$RUN_DIR/instance_$rid.log" 2>&1 &
  STARTED="$STARTED $!:instance_$rid"
  PIDS="$PIDS $rid:$!"
done
{
  echo "FLEET_PROFILE=\"$FLEET_PROFILE\""
  echo "FLEET_RUN_DIR=\"$RUN_DIR\""
  echo "FLEET_GROUPS=\"${STARTED}\""
  echo "FLEET_PIDS=\"${PIDS# }\""
  echo "FLEET_CARS=\"$CARS_STARTED\""
  echo "FLEET_EMULATORS=\"$EMUS_STARTED\""
  echo "FLEET_CAR_BRIDGES=\"$BRIDGES_STARTED\""
} >"$CURRENT"

# --- 6. ready ------------------------------------------------------------------------------------------
# shellcheck disable=SC2086
python3 "$HERE/fleet_probe.py" ready $FLEET_ROBOTS --timeout "$READY_TIMEOUT_S" >"$RUN_DIR/ready.json" 2>&1 \
  || fail "not ready within ${READY_TIMEOUT_S} s: $(tr -d '\n' <"$RUN_DIR/ready.json" | cut -c1-400)"
port_listening 9090 || fail "rosbridge :9090 does not listen"
for entry in $STARTED; do
  kill -0 "${entry%%:*}" 2>/dev/null || fail "${entry##*:} exited"
done
say "ready: $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(" ".join(f"{k}={v[:12]}" for k,v in sorted(d["digests"].items())))' "$RUN_DIR/ready.json")"
echo "FLEET: UP"
