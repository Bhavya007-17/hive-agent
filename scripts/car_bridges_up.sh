#!/usr/bin/env bash
# Start the rosbridge of every real car on the desktop (Phase A12): one per car, on this machine at
# ws://127.0.0.1:<rosbridge_port>, in that car's ROS domain. Each car's AgenticROS server (scripts/car_params.py
# rosbridge_url) and scripts/rosbridge_probe.py dial it; nothing runs on a car (rule 4). On the laptop the emulators'
# rosbridges (scripts/emulators_up.sh) serve these ports, so the laptop profile is refused.
#
#   scripts/car_bridges_up.sh [--robot ID]... [--dry-run]
#
# A sim robot is skipped, said so (its rosbridge is scripts/sim_up.sh's). First every car is planned, and any refusal
# stops the script before anything starts:
#   - the profile is laptop;
#   - no ROS environment: scripts/ros_env.sh <id> refuses a placeholder robot and a null car_rmw (desktop: car_rmw,
#     LOCALHOST discovery + ROS_STATIC_PEERS=<the car's ip>, no loopback pin);
#   - its body names no drive.cmd_topic (robots/<id>.yaml);
#   - its port already listens (the holder is named);
#   - no $HIVE_WS/install/setup.bash (build the workspace first);
#   - a bridge this script started earlier is alive (runs/car_bridges/current.env).
# Then each bridge starts in a process group of its own: rosbridge_server's websocket launch file, port:=<port>
# address:=127.0.0.1, under `source scripts/ros_env.sh <id>`, then $HIVE_WS/install/setup.bash (default ~/hive_ws:
# the workspace's rosbridge, hive-system's overlay where it is built, as fleet_up.sh's :9090 runs; each log names
# the rosbridge_library it imports). UP only when every bridge answers /rosapi/topics and lists its body's drive.cmd_topic
# (the car's own subscriber, seen through the static peer: fleet_up.sh starts the cmd guards after this) and is still
# alive; otherwise the log tails are printed and everything started here is stopped (INT, TERM, KILL).
# --dry-run: plan, print each bridge's environment and launch line, start nothing ("CAR BRIDGES: PLANNED").
#
# scripts/fleet_up.sh / fleet_down.sh call it (and car_bridges_down.sh) on the desktop profile only.
# Tests only, printed loudly when set: HIVE_FLEET_ROOT is the directory of the fleet files and .env (as for
# scripts/ros_env.sh), and the state then lives under it; HIVE_TEST_BIN is put first on each bridge's PATH after its
# ROS environment (a stand-in ros2). CAR_BRIDGES_READY_TIMEOUT_S (default 30) bounds the wait for every bridge.
#
# State: <root>/runs/car_bridges/<timestamp>/ (logs) and <root>/runs/car_bridges/current.env (car_bridges_down.sh).
# Last line: CAR BRIDGES: UP, PLANNED or FAIL. Exit status: 0 up or planned, 1 fail, 2 usage.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
READY_TIMEOUT_S="${CAR_BRIDGES_READY_TIMEOUT_S:-30}"
LAUNCH_FILE=rosbridge_websocket_launch.xml
HIVE_WS="${HIVE_WS:-$HOME/hive_ws}"
WS_SETUP="$HIVE_WS/install/setup.bash"

say() { echo "[car_bridges] $*"; }
verdict_fail() { echo "CAR BRIDGES: FAIL"; exit 1; }
usage() { echo "usage: car_bridges_up.sh [--robot ID]... [--dry-run]" >&2; exit 2; }

REQUESTED=()
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --robot) [ $# -ge 2 ] || usage; REQUESTED+=("$2"); shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,30p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) usage ;;
  esac
done
[[ "$READY_TIMEOUT_S" =~ ^[1-9][0-9]*$ ]] || { say "CAR_BRIDGES_READY_TIMEOUT_S must be whole seconds"; exit 2; }

port_listening() { ss -ltn 2>/dev/null | grep -qE "[:.]$1[[:space:]]"; }
port_holder() {   # who listens on port $1: the processes ss can see, else a note
  local users pid
  users="$(ss -ltnpH "sport = :$1" 2>/dev/null | grep -o 'users:(.*)' | head -1)"
  pid="$(grep -o 'pid=[0-9]*' <<<"$users" | head -1 | cut -d= -f2)"
  if [ -n "$pid" ]; then
    echo "$users: $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-160)"
  else
    echo "a process ss cannot name (another user's?)"
  fi
}

STARTED=""
UP=0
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
    for sig in INT TERM KILL; do
      kill -0 -- "-$pgid" 2>/dev/null || break
      kill "-$sig" -- "-$pgid" 2>/dev/null || true
      for _ in $(seq 1 20); do kill -0 -- "-$pgid" 2>/dev/null || break; sleep 0.25; done
    done
  done
  STARTED=""
}
WROTE_CURRENT=0
on_exit() {   # a run that is not UP stops what it started and drops its own state (never an earlier run's)
  [ "$UP" -eq 1 ] && return
  stop_started
  [ "$WROTE_CURRENT" -eq 0 ] || rm -f "$CURRENT"
}
trap on_exit EXIT
trap 'say "interrupted"; exit 1' INT TERM

# --- 1. profile ---------------------------------------------------------------------------------------------------
[ -x "$PY" ] || { say "no $PY: create the venv first (CLAUDE.md)"; verdict_fail; }
FLEET_ROOT="$ROOT"
if [ -n "${HIVE_FLEET_ROOT-}" ]; then
  say "TEST OVERRIDE: HIVE_FLEET_ROOT=$HIVE_FLEET_ROOT (the fleet files of a test, not the repo's)"
  FLEET_ROOT="$HIVE_FLEET_ROOT"
fi
[ -z "${HIVE_TEST_BIN-}" ] || say "TEST OVERRIDE: HIVE_TEST_BIN=$HIVE_TEST_BIN first on each bridge's PATH (a stand-in ros2)"
STATE_DIR="$FLEET_ROOT/runs/car_bridges"
CURRENT="$STATE_DIR/current.env"
profile="$("$PY" "$HERE/fleet.py" --root "$FLEET_ROOT" profile 2>&1)" \
  || { say "fleet profile not resolvable: $profile"; verdict_fail; }
if [ "$profile" != desktop ]; then
  say "REFUSED: profile $profile: car bridges are for the desktop's real cars; on the laptop scripts/emulators_up.sh"
  say "starts the emulated cars' rosbridges on these ports"
  verdict_fail
fi

# --- 2. the cars: id, domain, port, sim, the body's drive.cmd_topic (read and validated through scripts/fleet.py) -
rows="$("$PY" - "$HERE" "$FLEET_ROOT" "$ROOT" "${REQUESTED[@]}" <<'EOF' 2>&1
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import body
import fleet

root, repo, wanted = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
try:
    data = fleet.load_fleet(root / "fleet.desktop.yaml")
except fleet.FleetError as exc:
    sys.exit(f"fleet.desktop.yaml: {exc}")
problems = fleet.validate_fleet(data, "desktop")
if problems:
    sys.exit(f"fleet.desktop.yaml does not validate ({len(problems)} problems): " + "; ".join(problems))
robots = {robot["id"]: robot for robot in data["robots"]}
for rid in wanted:
    if rid not in robots:
        sys.exit(f"unknown robot id {rid!r} (fleet.desktop.yaml has: {' '.join(robots)})")
if len(set(wanted)) != len(wanted):
    sys.exit("a --robot is given twice")
robots_dir = (root if (root / "robots").is_dir() else repo) / "robots"
for rid in wanted or list(robots):
    robot = robots[rid]
    if robot.get("sim", False):
        print(rid, robot["domain_id"], robot["rosbridge_port"], "sim", "-")
        continue
    try:
        topic = (body.resolve(robots_dir, rid, "desktop").get("drive.cmd_topic") or {}).get("value") or "-"
    except body.BodyError as exc:
        sys.exit(f"{rid}: {exc}")
    print(rid, robot["domain_id"], robot["rosbridge_port"], "car", topic)
EOF
)" || { say "REFUSED: $rows"; verdict_fail; }
CARS=()
while IFS= read -r row; do
  read -r rid _ _ kind _ <<<"$row"
  if [ "$kind" = sim ]; then
    say "skip $rid: the sim robot, its rosbridge is scripts/sim_up.sh's"
  else
    CARS+=("$row")
  fi
done <<<"$rows"
say "profile desktop  cars: ${CARS[*]%% *}$([ "$DRY_RUN" -eq 1 ] && echo ' (dry run)')"
if [ ${#CARS[@]} -eq 0 ]; then
  UP=1
  say "no real car among the robots: nothing to start"
  [ "$DRY_RUN" -eq 1 ] && echo "CAR BRIDGES: PLANNED (dry run, nothing started)" || echo "CAR BRIDGES: UP"
  exit 0
fi

# --- 3. refuse to start twice ---------------------------------------------------------------------------------
if [ -f "$CURRENT" ]; then
  recorded="$(sed -n 's/^CAR_BRIDGES_GROUPS="\([0-9a-z_: ]*\)"$/\1/p' "$CURRENT")"
  for entry in $recorded; do
    if kill -0 -- "-${entry%%:*}" 2>/dev/null; then
      say "REFUSED: a car bridge started earlier is alive (${entry##*:}, process group ${entry%%:*}; $CURRENT)."
      say "Stop it first: scripts/car_bridges_down.sh"
      verdict_fail
    fi
  done
  say "note: $CURRENT names no live bridge (stale); it will be replaced"
fi

# --- 4. plan every car ------------------------------------------------------------------------------------------
[ -f "$WS_SETUP" ] || { say "REFUSED: no $WS_SETUP: build the workspace first (the bridges run its rosbridge)"; verdict_fail; }
declare -A ENVLINES
for row in "${CARS[@]}"; do
  read -r car domain port _ topic <<<"$row"
  lines="$(HIVE_FLEET=desktop bash "$HERE/ros_env.sh" "$car" 2>&1)" \
    || { say "REFUSED: no ROS environment for $car: $lines"; verdict_fail; }
  got="$(sed -n 's/^ROS_DOMAIN_ID=\([0-9]*\)$/\1/p' <<<"$lines")"
  [ "$got" = "$domain" ] || { say "REFUSED: ros_env.sh gave $car domain '${got}', fleet.desktop.yaml $domain"; verdict_fail; }
  [ "$topic" != - ] || { say "REFUSED: the body of $car names no drive.cmd_topic (robots/$car.yaml)"; verdict_fail; }
  if port_listening "$port"; then
    say "REFUSED: port $port ($car) already listens: $(port_holder "$port")"
    verdict_fail
  fi
  ENVLINES[$car]="$(tr '\n' ' ' <<<"$lines")"
  say "plan $car: domain $domain, ws://127.0.0.1:$port, UP when /rosapi/topics lists $topic"
  say "  env ${ENVLINES[$car]}+ $WS_SETUP:"
  # the launch file through a variable: this file's one literal launch line is the start below (a scan for the
  # places that start a rosbridge finds that one)
  say "  setsid ros2 launch rosbridge_server $LAUNCH_FILE port:=$port address:=127.0.0.1"
done
if [ "$DRY_RUN" -eq 1 ]; then
  UP=1
  echo "CAR BRIDGES: PLANNED (dry run, nothing started)"
  exit 0
fi

# --- 5. start ---------------------------------------------------------------------------------------------------
RUN_DIR="$STATE_DIR/$(date +%Y%m%dT%H%M%S)"
mkdir -p "$RUN_DIR"
for row in "${CARS[@]}"; do
  read -r car domain port _ _ <<<"$row"
  log="$RUN_DIR/rosbridge_$car.log"
  (
    export HIVE_FLEET=desktop
    # shellcheck source=scripts/ros_env.sh
    source "$HERE/ros_env.sh" "$car" || exit 1
    set +u; source "$WS_SETUP"; set -u  # the workspace, as fleet_up.sh's :9090 rosbridge
    export PATH="$ROOT/.venv/bin:$PATH"  # the bridge's #!/usr/bin/env python3: the venv's, as fleet_up.sh
    python3 -c 'import os, rosbridge_library as r; print("rosbridge_library:", os.path.dirname(r.__file__))' \
      || echo "rosbridge_library: not importable"
    [ -z "${HIVE_TEST_BIN-}" ] || export PATH="$HIVE_TEST_BIN:$PATH"
    exec setsid ros2 launch rosbridge_server rosbridge_websocket_launch.xml "port:=$port" address:=127.0.0.1
  ) >"$log" 2>&1 &
  STARTED="$STARTED $!:$car"
  say "started the rosbridge of $car: process group $!, domain $domain, ws://127.0.0.1:$port (log: $log)"
done
{
  echo "CAR_BRIDGES_RUN_DIR=\"$RUN_DIR\""
  echo "CAR_BRIDGES_GROUPS=\"${STARTED# }\""
  echo "CAR_BRIDGES_PORTS=\"$(for row in "${CARS[@]}"; do read -r _ _ p _ _ <<<"$row"; printf '%s ' "$p"; done)\""
} >"$CURRENT"
WROTE_CURRENT=1

# --- 6. ready: each bridge answers /rosapi/topics and lists its car's command topic ---------------------------
bridge_topics() {   # the topics the rosbridge at port $1 lists, one per line; status 1 when it does not answer
  "$PY" - "$HERE" "ws://127.0.0.1:$1" <<'EOF' 2>&1
import sys

sys.path.insert(0, sys.argv[1])
import rosbridge_probe

try:
    with rosbridge_probe.RosbridgeClient(sys.argv[2], connect_timeout_s=2) as client:
        print("\n".join(sorted(client.topics())))
except rosbridge_probe.RosbridgeError as exc:
    print(exc)
    sys.exit(1)
EOF
}
deadline=$(( $(date +%s) + READY_TIMEOUT_S ))
for entry in $STARTED; do
  pid="${entry%%:*}"
  car="${entry##*:}"
  row="$(grep -m1 "^$car " <<<"$rows")"
  read -r _ _ port _ topic <<<"$row"
  ok=0 why="port $port does not listen"
  while [ "$(date +%s)" -lt "$deadline" ]; do
    kill -0 "$pid" 2>/dev/null || { why="the bridge exited"; break; }
    if port_listening "$port"; then
      if listed="$(bridge_topics "$port")"; then
        grep -qxF -- "$topic" <<<"$listed" && { ok=1; break; }
        why="/rosapi/topics answers without $topic ($(grep -c . <<<"$listed") topics)"
      else
        why="/rosapi/topics: $(tail -1 <<<"$listed")"
      fi
    fi
    sleep 0.5
  done
  if [ "$ok" -ne 1 ]; then
    say "the rosbridge of $car is not up within ${READY_TIMEOUT_S} s: $why"
    say "last lines of $RUN_DIR/rosbridge_$car.log:"
    tail -12 "$RUN_DIR/rosbridge_$car.log"
    verdict_fail
  fi
  say "$car: ws://127.0.0.1:$port answers /rosapi/topics and lists $topic"
done
for entry in $STARTED; do
  kill -0 "${entry%%:*}" 2>/dev/null || { say "the rosbridge of ${entry##*:} exited"; verdict_fail; }
done
UP=1
echo "CAR BRIDGES: UP"
