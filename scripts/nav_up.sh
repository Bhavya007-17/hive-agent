#!/usr/bin/env bash
# Start the nav stack of one car on this machine, in the car's ROS domain (hive_car_stack/launch/
# nav_stack.launch.py). A6, localization slam: static TF, icp_odometry, slam_toolbox, Nav2 without AMCL, the pose
# publisher. A10, localization tracked: map_server with its peer localizer's snapshot of the observer's map and Nav2
# on it (no sensor, no SLAM; the localizer publishes the pose and TF; docs/TRACKING.md).
#
#   scripts/nav_up.sh <robot_id>
#
# A slam car must stand on its start mark (arena/arena.<profile>.yaml start_poses.<robot_id>): SLAM starts there,
# so the map frame is the arena frame. A tracked car needs its peer localizer up (scripts/track_up.sh: the live
# localizer of runs/track/<robot_id>.env is passed to nav_params.py as --track).
# Refused, before anything starts, when: the parameters do not build (scripts/nav_params.py: localization slam or
# tracked, no unknown mount / footprint / floor / start mark; a tracked car without a live peer localizer), a nav
# stack this script started for the car is alive (runs/nav/<robot_id>.env), the domain already has a slam_toolbox or
# bt_navigator node, or the car's cmd guard is not up (no /hive/guard_state: Nav2's velocity reaches the car only
# through the guard's /hive/cmd_vel_nav).
# UP, slam: /hive/localization_state says ok and the navigate_to_pose and compute_path_to_pose action servers
# answer. UP, tracked: map_server's /map arrived and every Nav2 node is configured (bt_navigator inactive or
# active). Its costmaps wait for the localizer's first TF, which comes only once the track is confirmed
# (navigate_to's confirm_track drive), so Nav2 activates then; if the state already says ok, UP waits for
# bt_navigator active and navigate_to_pose. Otherwise the log's tail is printed and the stack is stopped
# (SIGINT, then TERM, then KILL).
#
# State: runs/nav/<timestamp>/<robot_id>/ (params, launch.log) and runs/nav/<robot_id>.env (read by nav_down.sh).
# Last line: NAV STACK: UP or NAV STACK: FAIL. Exit status: 0 up, 1 fail, 2 usage.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
STATE_DIR="$ROOT/runs/nav"
READY_TIMEOUT_S="${HIVE_NAV_READY_TIMEOUT_S:-60}"
say() { echo "[nav] $*"; }
fail() { echo "NAV STACK: FAIL"; exit 1; }
[ "$#" -eq 1 ] && [ "${1#-}" = "$1" ] || { echo "usage: nav_up.sh <robot_id>" >&2; exit 2; }
ROBOT="$1"
cd "$ROOT" || fail
[ -x "$PY" ] || { say "no $PY"; fail; }
CURRENT="$STATE_DIR/$ROBOT.env"

for state in "$CURRENT" "$STATE_DIR/current.env"; do  # current.env: a stack started before per-car state (A6-A9)
  [ -f "$state" ] || continue
  NAV_PGID=""; NAV_ROBOT=""
  # shellcheck disable=SC1090
  source "$state"
  if [ "$state" = "$CURRENT" ] || [ "${NAV_ROBOT-}" = "$ROBOT" ]; then
    if [ -n "${NAV_PGID-}" ] && kill -0 -- "-$NAV_PGID" 2>/dev/null; then
      say "REFUSED: the nav stack of $ROBOT started by this script is alive (pgid $NAV_PGID): scripts/nav_down.sh $ROBOT"
      fail
    fi
    rm -f "$state"
  fi
done
# a tracked car's peer localizer: only a live one is passed on (nav_params.py refuses a tracked car without it)
track=()
TRACK_ENV="$ROOT/runs/track/$ROBOT.env"
if [ -f "$TRACK_ENV" ]; then
  TRACK_PGID=""; TRACK_DIR=""
  # shellcheck disable=SC1090
  source "$TRACK_ENV"
  if [ -n "$TRACK_PGID" ] && kill -0 -- "-$TRACK_PGID" 2>/dev/null; then
    track=(--track "$TRACK_DIR")
  else
    say "runs/track/$ROBOT.env names a peer localizer that is not running (pgid ${TRACK_PGID:-?})"
  fi
fi
profile="$("$PY" "$HERE/fleet.py" profile 2>&1)" || { say "no fleet profile: $profile"; fail; }
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$STATE_DIR/$STAMP/$ROBOT"
mkdir -p "$OUT"
"$PY" "$HERE/nav_params.py" build "$ROBOT" --out "$OUT/params" "${track[@]}" || fail
read -r LOCALIZATION about <<<"$("$PY" - "$OUT/params/nav-params.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
if d["localization"] == "tracked":
    t = d["track"]
    print("tracked", f"tracked by {t['observer']} on its map ({t['map_yaml']}, lease epoch {t['lease_epoch']}); "
          "Nav2 activates on the localizer's first TF (after navigate_to's confirm_track)")
else:
    s = d["start_pose"]
    print("slam", f"SLAM starts at the start mark {s['x']} {s['y']} {s['yaw']} ({s['source']}): the car must stand there")
EOF
)"
[ -n "${LOCALIZATION-}" ] || { say "unreadable $OUT/params/nav-params.json"; fail; }
say "$ROBOT ($profile): $about"

# the car's ROS environment: laptop scripts/ros_local_env.sh, desktop the fleet's car_rmw and the car's ip
# shellcheck source=scripts/ros_env.sh
source "$HERE/ros_env.sh" "$ROBOT" || { say "REFUSED: no ROS environment for $ROBOT"; fail; }
say "domain $ROS_DOMAIN_ID  RMW $RMW_IMPLEMENTATION"

# probe look                         -> "<slam/bt nodes> <guard_state seen 0|1>"
# probe ready <pid> <s> <localization> -> waits for the UP rule above while <pid> lives
probe() {
  "$PY" - "$@" <<'EOF'
import json, os, sys, time
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
rclpy.init(args=[])
node = rclpy.create_node(f"nav_up_probe_{os.getpid()}", enable_rosout=False, start_parameter_services=False)
ex = SingleThreadedExecutor(); ex.add_node(node)
seen = {"guard": 0, "state": None, "map": None}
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
pid, timeout, localization = int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
nav = ActionClient(node, NavigateToPose, "/navigate_to_pose")
path = ActionClient(node, ComputePathToPose, "/compute_path_to_pose")
if localization == "tracked":
    from lifecycle_msgs.srv import GetState
    from nav_msgs.msg import OccupancyGrid
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(OccupancyGrid, "/map", lambda m: seen.__setitem__("map", m.info), latched)
    bt = node.create_client(GetState, "/bt_navigator/get_state")
def bt_state():
    """bt_navigator's lifecycle state id (2 inactive, 3 active) or None"""
    if not bt.service_is_ready():
        return None
    future = bt.call_async(GetState.Request())
    spin(2.0, future.done)
    return future.result().current_state.id if future.done() and future.result() else None
end = time.monotonic() + timeout
last = None
while time.monotonic() < end:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        print("the launch exited"); sys.exit(3)
    spin(0.5)
    state = seen["state"]
    ok = bool(state and state.get("ok"))
    if localization != "tracked":
        if ok and nav.server_is_ready() and path.server_is_ready():
            print(f"localization {json.dumps(state)}; navigate_to_pose and compute_path_to_pose ready"); sys.exit(0)
        continue
    if seen["map"] is None:
        continue
    last = bt_state()
    m = seen["map"]
    grid = f"/map {m.width}x{m.height} at {m.resolution:g} m"
    if last == 3 and nav.server_is_ready():
        print(f"{grid}; bt_navigator active, navigate_to_pose ready; localization {json.dumps(state)}"); sys.exit(0)
    if last == 2 and not ok:
        print(f"{grid}; every Nav2 node configured, bt_navigator inactive: Nav2 activates on the localizer's first "
              f"TF (localization {json.dumps(state)})"); sys.exit(0)
if localization == "tracked":
    print(f"not ready in {timeout:g} s: /map {'seen' if seen['map'] else 'not seen'}, bt_navigator state {last}, "
          f"localization {seen['state']}")
else:
    print(f"not ready in {timeout:g} s: localization {seen['state']}, navigate_to_pose ready {nav.server_is_ready()}, "
          f"compute_path_to_pose ready {path.server_is_ready()}")
sys.exit(1)
EOF
}

read -r others guard <<<"$(probe look)"
[ "${others:-1}" -eq 0 ] || { say "REFUSED: domain $ROS_DOMAIN_ID already has a slam_toolbox or bt_navigator node"; fail; }
[ "${guard:-0}" -eq 1 ] || { say "REFUSED: no /hive/guard_state in domain $ROS_DOMAIN_ID: start scripts/car_stack_up.sh --robot $ROBOT first"; fail; }

mkdir -p "$STATE_DIR"
setsid ros2 launch "$ROOT/hive_car_stack/launch/nav_stack.launch.py" "params_dir:=$OUT/params" "python:=$PY" \
  >"$OUT/launch.log" 2>&1 &
PGID=$!
printf 'NAV_PGID=%s\nNAV_ROBOT=%s\nNAV_DIR=%s\nNAV_DOMAIN=%s\nNAV_LOCALIZATION=%s\n' "$PGID" "$ROBOT" "$OUT" \
  "$ROS_DOMAIN_ID" "$LOCALIZATION" >"$CURRENT"
say "launched (pgid $PGID, log $OUT/launch.log)"
if msg="$(probe ready "$PGID" "$READY_TIMEOUT_S" "$LOCALIZATION")"; then
  say "$msg"
  echo "NAV STACK: UP"
  exit 0
fi
say "$msg"
tail -n 25 "$OUT/launch.log" | sed 's/^/[nav]   /'
bash "$HERE/nav_down.sh" "$ROBOT" >/dev/null 2>&1
fail
