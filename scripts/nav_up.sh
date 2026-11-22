#!/usr/bin/env bash
# Start the A6 nav stack of one car on this machine, in the car's ROS domain (hive_car_stack/launch/
# nav_stack.launch.py: static TF, icp_odometry, slam_toolbox, Nav2 without AMCL, the pose publisher).
#
#   scripts/nav_up.sh <robot_id>
#
# The car must stand on its start mark (arena/arena.<profile>.yaml start_poses.<robot_id>): SLAM starts there, so
# the map frame is the arena frame. Refused, before anything starts, when: the parameters do not build
# (scripts/nav_params.py: localization slam, no unknown mount / footprint / floor / start mark), a nav stack this
# script started is alive (runs/nav/current.env), the domain already has a slam_toolbox or bt_navigator node, or
# the car's cmd guard is not up (no /hive/guard_state: Nav2's velocity goes to /hive/cmd_vel_nav only). UP only when
# /hive/localization_state says ok and the navigate_to_pose and compute_path_to_pose action servers answer;
# otherwise the log's tail is printed and the stack is stopped (SIGINT, then TERM, then KILL).
#
# State: runs/nav/<timestamp>/<robot_id>/ (params, launch.log) and runs/nav/current.env (read by nav_down.sh).
# Last line: NAV STACK: UP or NAV STACK: FAIL. Exit status: 0 up, 1 fail, 2 usage.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
STATE_DIR="$ROOT/runs/nav"
CURRENT="$STATE_DIR/current.env"
READY_TIMEOUT_S="${HIVE_NAV_READY_TIMEOUT_S:-60}"
say() { echo "[nav] $*"; }
fail() { echo "NAV STACK: FAIL"; exit 1; }
[ "$#" -eq 1 ] && [ "${1#-}" = "$1" ] || { echo "usage: nav_up.sh <robot_id>" >&2; exit 2; }
ROBOT="$1"
cd "$ROOT" || fail
[ -x "$PY" ] || { say "no $PY"; fail; }

if [ -f "$CURRENT" ]; then
  # shellcheck disable=SC1090
  source "$CURRENT"
  if [ -n "${NAV_PGID-}" ] && kill -0 -- "-$NAV_PGID" 2>/dev/null; then
    say "REFUSED: the nav stack of ${NAV_ROBOT-?} started by this script is alive (pgid $NAV_PGID): scripts/nav_down.sh"
    fail
  fi
  rm -f "$CURRENT"
fi
profile="$("$PY" "$HERE/fleet.py" profile 2>&1)" || { say "no fleet profile: $profile"; fail; }
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$STATE_DIR/$STAMP/$ROBOT"
mkdir -p "$OUT"
"$PY" "$HERE/nav_params.py" build "$ROBOT" --out "$OUT/params" || fail
start="$("$PY" -c 'import json,sys; s=json.load(open(sys.argv[1]))["start_pose"]; print(s["x"], s["y"], s["yaw"], "("+s["source"]+")")' "$OUT/params/nav-params.json")"
say "$ROBOT ($profile): SLAM starts at the start mark $start: the car must stand there"

if [ "$profile" = laptop ]; then
  # shellcheck source=scripts/ros_local_env.sh
  source "$HERE/ros_local_env.sh"
else
  set +u; source /opt/ros/jazzy/setup.bash; set -u
fi
# shellcheck source=scripts/fleet_env.sh
source "$HERE/fleet_env.sh" "$ROBOT" || { say "REFUSED: no ROS environment for $ROBOT"; fail; }
say "domain $ROS_DOMAIN_ID"

# probe look            -> "<slam/bt nodes> <guard_state seen 0|1>"
# probe ready <pid> <s> -> waits for localization ok + both action servers while <pid> lives
probe() {
  "$PY" - "$@" <<'EOF'
import json, os, sys, time
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String
rclpy.init(args=[])
node = rclpy.create_node(f"nav_up_probe_{os.getpid()}", enable_rosout=False, start_parameter_services=False)
ex = SingleThreadedExecutor(); ex.add_node(node)
seen = {"guard": 0, "state": None}
node.create_subscription(String, "/hive/guard_state", lambda m: seen.__setitem__("guard", 1), 10)
node.create_subscription(String, "/hive/localization_state", lambda m: seen.__setitem__("state", json.loads(m.data)), 10)
def spin(s, until=lambda: False):
    end = time.monotonic() + s
    while time.monotonic() < end and not until():
        ex.spin_once(timeout_sec=0.1)
if sys.argv[1] == "look":
    spin(3.0)
    names = [n for n, _ in node.get_node_names_and_namespaces()]
    print(sum(names.count(k) for k in ("slam_toolbox", "bt_navigator")), seen["guard"])
    sys.exit(0)
from nav2_msgs.action import ComputePathToPose, NavigateToPose
pid, timeout = int(sys.argv[2]), float(sys.argv[3])
nav = ActionClient(node, NavigateToPose, "/navigate_to_pose")
path = ActionClient(node, ComputePathToPose, "/compute_path_to_pose")
end = time.monotonic() + timeout
while time.monotonic() < end:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        print("the launch exited"); sys.exit(3)
    spin(0.5)
    state = seen["state"]
    if state and state.get("ok") and nav.server_is_ready() and path.server_is_ready():
        print(f"localization {json.dumps(state)}; navigate_to_pose and compute_path_to_pose ready"); sys.exit(0)
print(f"not ready in {timeout:g} s: localization {seen['state']}, navigate_to_pose ready {nav.server_is_ready()}, "
      f"compute_path_to_pose ready {path.server_is_ready()}")
sys.exit(1)
EOF
}

read -r others guard <<<"$(probe look)"
[ "${others:-1}" -eq 0 ] || { say "REFUSED: domain $ROS_DOMAIN_ID already has a slam_toolbox or bt_navigator node"; fail; }
[ "${guard:-0}" -eq 1 ] || { say "REFUSED: no /hive/guard_state in domain $ROS_DOMAIN_ID: start scripts/car_stack_up.sh --robot $ROBOT first"; fail; }

setsid ros2 launch "$ROOT/hive_car_stack/launch/nav_stack.launch.py" "params_dir:=$OUT/params" "python:=$PY" \
  >"$OUT/launch.log" 2>&1 &
PGID=$!
printf 'NAV_PGID=%s\nNAV_ROBOT=%s\nNAV_DIR=%s\nNAV_DOMAIN=%s\n' "$PGID" "$ROBOT" "$OUT" "$ROS_DOMAIN_ID" >"$CURRENT"
say "launched (pgid $PGID, log $OUT/launch.log)"
if msg="$(probe ready "$PGID" "$READY_TIMEOUT_S")"; then
  say "$msg"
  echo "NAV STACK: UP"
  exit 0
fi
say "$msg"
tail -n 25 "$OUT/launch.log" | sed 's/^/[nav]   /'
"$HERE/nav_down.sh" >/dev/null 2>&1
fail
