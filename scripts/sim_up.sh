#!/usr/bin/env bash
# Start one simulated robot (fleet `sim: true`, Phase A5) headless, and its rosbridge (not hardware):
#
#   scripts/sim_up.sh <robot_id> <package> <launch file> [launch args...]
#   e.g. scripts/sim_up.sh sim_amr_01 synapse_sim sim_amr.launch.py gui:=false
#
# The launch is the robot's own (`ros2 launch <package> <launch file> [args]`, from the installed workspace,
# ~/hive_ws/install) in the robot's ROS domain (scripts/ros_env.sh <robot_id>), with Gazebo transport kept on
# this machine and apart from any other simulation: GZ_IP=127.0.0.1, GZ_PARTITION=<robot_id>. Then one rosbridge
# on the robot's port, bound to 127.0.0.1, as for every car. Nothing here names a robot: the topics it waits for
# come from robots/<robot_id>.yaml (scripts/car_params.py).
#
# Refused when the robot is not a sim robot of the active fleet, when a simulation this script started is alive
# (runs/sim/current.env), when the robot's rosbridge port listens, when a Gazebo of the same partition runs, or
# when the robot's domain already has a subscriber on its command topic. UP only when the rosbridge lists the
# command topic and every sensor topic of the body delivers a message through it; otherwise the last log lines are
# printed and everything started here is stopped.
#
# State: runs/sim/<timestamp>/ (logs) and runs/sim/current.env (read by scripts/sim_down.sh).
# Last line: SIM: UP or SIM: FAIL. Exit status: 0 up, 1 fail, 2 usage.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
HIVE_WS="${HIVE_WS:-$HOME/hive_ws}"
STATE_DIR="$ROOT/runs/sim"
CURRENT="$STATE_DIR/current.env"
READY_TIMEOUT_S="${SIM_READY_TIMEOUT_S:-180}"

say() { echo "[sim] $*"; }
verdict_fail() { echo "SIM: FAIL"; exit 1; }
usage() { echo "usage: sim_up.sh <robot_id> <package> <launch file> [launch args...]" >&2; exit 2; }

[ $# -ge 3 ] || usage
ROBOT="$1"; shift
[[ "$ROBOT" =~ ^[a-z][a-z0-9_]*$ ]] || usage
LAUNCH=("$@")

port_listening() { ss -ltn 2>/dev/null | grep -qE "[:.]$1[[:space:]]"; }
gz_of_partition() {   # pids of Gazebo processes whose environment has GZ_PARTITION=$1
  local pid
  for pid in $(pgrep -f 'gz sim' 2>/dev/null); do
    tr '\0' '\n' <"/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$1" && echo "$pid"
  done
}

STARTED=""
UP=0
stop_started() {
  local entry pgid sig
  for entry in $STARTED; do
    pgid="${entry%%:*}"
    for _ in $(seq 1 20); do
      kill -0 -- "-$pgid" 2>/dev/null && break
      kill -0 "$pgid" 2>/dev/null || break
      sleep 0.1
    done
    for sig in INT TERM KILL; do
      kill -0 -- "-$pgid" 2>/dev/null || break
      kill "-$sig" -- "-$pgid" 2>/dev/null || true
      for _ in $(seq 1 20); do kill -0 -- "-$pgid" 2>/dev/null || break; sleep 0.5; done
    done
  done
  local pid
  for pid in $(gz_of_partition "$ROBOT"); do kill -KILL "$pid" 2>/dev/null || true; done
  STARTED=""
}
on_exit() { [ "$UP" -eq 1 ] || stop_started; }
trap on_exit EXIT

# --- 1. the robot: a sim robot of the active fleet, its environment and its body's topics ----------------
[ -x "$PY" ] || { say "no $PY: create the venv first (CLAUDE.md)"; verdict_fail; }
# the robot's ROS environment first, then the overlay, which must stay in front of the ROS base
# shellcheck source=scripts/ros_env.sh
source "$HERE/ros_env.sh" "$ROBOT" || { say "REFUSED: no ROS environment for $ROBOT"; verdict_fail; }
set +u; source "$HIVE_WS/install/setup.bash"; set -u
plan="$("$PY" - "$HERE" "$ROOT" "$ROBOT" <<'EOF' 2>&1
import os
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import car_params
import fleet

root, rid = Path(sys.argv[2]), sys.argv[3]
try:
    profile = fleet.resolve_profile(os.environ, root / ".env")
    data = fleet.load_fleet(root / f"fleet.{profile}.yaml")
    problems = fleet.validate_fleet(data, profile)
    if problems:
        raise fleet.FleetError("; ".join(problems))
    robot = next((r for r in data["robots"] if r["id"] == rid), None)
    if robot is None or not robot.get("sim", False):
        raise fleet.FleetError(f"{rid} is not a sim robot (sim: true) of fleet.{profile}.yaml")
    params = car_params.resolve(root, rid, profile)
except (fleet.FleetError, car_params.CarParamsError) as exc:
    print(f"REFUSED: {exc}")
    sys.exit(1)
print(f"PROFILE {profile}")
print(f"PORT {robot['rosbridge_port']}")
print(f"CMD {params['topics']['cmd_vel']} {params['types']['cmd_vel']}")
for key in ("lidar", "camera"):
    if params["topics"].get(key):
        print(f"SENSOR {params['topics'][key]} {params['types'][key]}")
EOF
)" || { say "$plan"; verdict_fail; }
PROFILE="$(sed -n 's/^PROFILE //p' <<<"$plan")"
PORT="$(sed -n 's/^PORT //p' <<<"$plan")"
read -r CMD_TOPIC _ <<<"$(sed -n 's/^CMD //p' <<<"$plan")"
mapfile -t SENSORS < <(sed -n 's/^SENSOR //p' <<<"$plan")
export GZ_IP=127.0.0.1 GZ_PARTITION="$ROBOT"
say "profile $PROFILE  robot $ROBOT (sim, not hardware)  domain $ROS_DOMAIN_ID  rosbridge ws://127.0.0.1:$PORT"
say "launch: ros2 launch ${LAUNCH[*]}  (GZ_IP=$GZ_IP GZ_PARTITION=$GZ_PARTITION)"

# --- 2. refuse to start twice or next to anything that already lives there --------------------------------
if [ -f "$CURRENT" ]; then
  for entry in $(sed -n 's/^SIM_GROUPS="\([0-9a-z_: ]*\)"$/\1/p' "$CURRENT"); do
    if kill -0 -- "-${entry%%:*}" 2>/dev/null; then
      say "REFUSED: a simulation started earlier is alive (process group ${entry%%:*}); run scripts/sim_down.sh"
      verdict_fail
    fi
  done
fi
port_listening "$PORT" && { say "REFUSED: port $PORT already listens"; verdict_fail; }
[ -z "$(gz_of_partition "$ROBOT")" ] || { say "REFUSED: a Gazebo of partition $ROBOT already runs"; verdict_fail; }
seen="$("$PY" "$HERE/graph_probe.py" "$ROS_DOMAIN_ID" --wait 2 2>&1)" || { say "cannot query domain $ROS_DOMAIN_ID: $seen"; verdict_fail; }
if grep -qE "^$CMD_TOPIC .* subs=[1-9]" <<<"$seen"; then
  say "REFUSED: domain $ROS_DOMAIN_ID already has a subscriber on $CMD_TOPIC (a robot lives there)"; verdict_fail
fi

# --- 3. start ------------------------------------------------------------------------------------------------
RUN_DIR="$STATE_DIR/$(date -u +%Y%m%dT%H%M%S)"
mkdir -p "$RUN_DIR"
say "starting the simulation (log: $RUN_DIR/sim.log)"
setsid ros2 launch "${LAUNCH[@]}" >"$RUN_DIR/sim.log" 2>&1 &
STARTED="$!:sim"
say "starting the rosbridge of $ROBOT (log: $RUN_DIR/rosbridge_$ROBOT.log)"
# rosbridge_websocket and rosapi_node start with #!/usr/bin/env python3: the venv's, as fleet_up.sh
PATH="$ROOT/.venv/bin:$PATH" setsid ros2 launch rosbridge_server rosbridge_websocket_launch.xml "port:=$PORT" \
  address:=127.0.0.1 \
  >"$RUN_DIR/rosbridge_$ROBOT.log" 2>&1 &
STARTED="$STARTED $!:rosbridge"
{
  echo "# written by scripts/sim_up.sh, read by scripts/sim_down.sh"
  echo "SIM_ROBOT=\"$ROBOT\""
  echo "SIM_RUN_DIR=\"$RUN_DIR\""
  echo "SIM_GROUPS=\"$STARTED\""
  echo "SIM_PORT=\"$PORT\""
} >"$CURRENT"

# --- 4. ready: the rosbridge lists the command topic and every sensor topic delivers a message ---------------
ready_check() {
  "$PY" - "$HERE" "ws://127.0.0.1:$PORT" "$CMD_TOPIC" "${SENSORS[@]}" <<'EOF'
import sys

sys.path.insert(0, sys.argv[1])
import rosbridge_probe

url, cmd, sensors = sys.argv[2], sys.argv[3], [s.split() for s in sys.argv[4:]]
try:
    with rosbridge_probe.RosbridgeClient(url) as client:
        if cmd not in client.topics():
            print(f"waiting for {cmd} through the rosbridge")
            sys.exit(1)
        for topic, msg_type in sensors:
            got = client.collect(topic, msg_type, 5.0, count=1)
            if not got:
                print(f"waiting for a message on {topic}")
                sys.exit(1)
            print(f"{topic}: a message through the rosbridge")
except (rosbridge_probe.RosbridgeError, OSError) as exc:
    print(f"waiting for the rosbridge: {exc}")
    sys.exit(1)
EOF
}
deadline=$((SECONDS + READY_TIMEOUT_S))
ready=0 died="" last=""
while [ "$SECONDS" -lt "$deadline" ]; do
  for entry in $STARTED; do
    kill -0 "${entry%%:*}" 2>/dev/null || kill -0 -- "-${entry%%:*}" 2>/dev/null || died="${entry##*:}"
  done
  [ -z "$died" ] || break
  if port_listening "$PORT" && last="$(ready_check 2>&1)"; then ready=1; break; fi
  sleep 2
done
if [ "$ready" -ne 1 ]; then
  if [ -n "$died" ]; then say "$died exited during start"; else say "not ready within ${READY_TIMEOUT_S} s: ${last:-port $PORT}"; fi
  for log in "$RUN_DIR"/*.log; do say "last lines of $log:"; tail -8 "$log"; done
  verdict_fail
fi
UP=1
sed 's/^/[sim]   /' <<<"$last"
say "process groups: $STARTED   logs: $RUN_DIR   stop: scripts/sim_down.sh"
echo "SIM: UP"
