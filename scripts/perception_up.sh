#!/usr/bin/env bash
# Start the B2 perception node of one camera robot on this machine, in the car's ROS domain
# (hive_car_stack/perception_node.py; docs: hive_agent/hive_agent/perception/core.py).
#
#   scripts/perception_up.sh <robot_id> [--backend NAME --weights W]
#
# The node first sets the camera driver's runtime parameters of robots/driver/<robot_id>.yaml for this profile
# (desktop: the B1 RealSense profile and align_depth; rule 4), logged in its log, then serves /hive/perception/detect
# and /hive/perception/track and publishes /hive/perception/state.
# Refused, before anything starts, when: the parameters do not build (scripts/perception_params.py: no camera or
# depth, an unknown fact, the emulated detector off the laptop, no desktop detector chosen), a perception node this
# script started for the robot is alive (runs/perception/<robot_id>.env), or the domain already has a
# /hive/perception/state publisher.
# UP: a state with fps > 0, a floor fit and no error arrived within HIVE_PERCEPTION_READY_TIMEOUT_S (default 120 s:
# driver parameters, model load). Otherwise the log's tail is printed and the node is stopped.
#
# State: runs/perception/<stamp>/<robot_id>/ (perception-params.json, node.log) and runs/perception/<robot_id>.env
# (read by perception_down.sh). Detections are saved under runs/perception/<robot_id>/.
# Last line: PERCEPTION: UP or PERCEPTION: FAIL. Exit status: 0 up, 1 fail, 2 usage.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
STATE_DIR="$ROOT/runs/perception"
HIVE_WS="${HIVE_WS:-$HOME/hive_ws}"
READY_TIMEOUT_S="${HIVE_PERCEPTION_READY_TIMEOUT_S:-120}"
say() { echo "[perception] $*"; }
fail() { echo "PERCEPTION: FAIL"; exit 1; }
[ "$#" -ge 1 ] && [ "${1#-}" = "$1" ] || { echo "usage: perception_up.sh <robot_id> [--backend B --weights W]" >&2; exit 2; }
ROBOT="$1"; shift
extra=("$@")
cd "$ROOT" || fail
[ -x "$PY" ] || { say "no $PY"; fail; }
[ -f "$HIVE_WS/install/setup.bash" ] || { say "no $HIVE_WS/install/setup.bash (hive_interfaces): build the workspace first"; fail; }
CURRENT="$STATE_DIR/$ROBOT.env"
if [ -f "$CURRENT" ]; then
  PERCEPTION_PGID=""
  # shellcheck disable=SC1090
  source "$CURRENT"
  if [ -n "${PERCEPTION_PGID-}" ] && kill -0 -- "-$PERCEPTION_PGID" 2>/dev/null; then
    say "REFUSED: the perception node of $ROBOT started by this script is alive (pgid $PERCEPTION_PGID): scripts/perception_down.sh $ROBOT"
    fail
  fi
  rm -f "$CURRENT"
fi
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$STATE_DIR/$STAMP/$ROBOT"
mkdir -p "$OUT"
"$PY" "$HERE/perception_params.py" build "$ROBOT" --out "$OUT" "${extra[@]}" || fail

# shellcheck source=scripts/ros_env.sh
source "$HERE/ros_env.sh" "$ROBOT" || { say "REFUSED: no ROS environment for $ROBOT"; fail; }
set +u; source "$HIVE_WS/install/setup.bash"; set -u
export PYTHONPATH="$ROOT/hive_car_stack:$ROOT/hive_agent${PYTHONPATH:+:$PYTHONPATH}"
say "domain $ROS_DOMAIN_ID  RMW $RMW_IMPLEMENTATION"

# probe look            -> number of /hive/perception/state publishers in the domain
# probe ready <pid> <s> -> waits for a good state while <pid> lives; prints the last state
probe() {
  "$PY" - "$@" <<'EOF'
import json, os, sys, time
import rclpy
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String
rclpy.init(args=[])
node = rclpy.create_node(f"perception_up_probe_{os.getpid()}", enable_rosout=False, start_parameter_services=False)
ex = SingleThreadedExecutor(); ex.add_node(node)
if sys.argv[1] == "look":
    end = time.monotonic() + 3.0
    while time.monotonic() < end:
        ex.spin_once(timeout_sec=0.1)
    print(node.count_publishers("/hive/perception/state")); sys.exit(0)
pid, timeout = int(sys.argv[2]), float(sys.argv[3])
seen = {}
node.create_subscription(String, "/hive/perception/state", lambda m: seen.__setitem__("s", json.loads(m.data)), 10)
end = time.monotonic() + timeout
while time.monotonic() < end:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        print("the node exited"); sys.exit(3)
    ex.spin_once(timeout_sec=0.2)
    s = seen.get("s")
    if s and not s.get("error") and (s.get("fps") or 0) > 0 and (s.get("floor") or {}).get("ok"):
        f = s["floor"]
        print(f"state: fps {s['fps']} frame_age_s {s['frame_age_s']} pair_skew_s {s['pair_skew_s']} floor height "
              f"{f['camera_height_m']} m tilt {f['tilt_deg']} deg inliers {f['inlier_share']}; sanity "
              f"{json.dumps(s['sanity'])}; corridor_clear_m {s['corridor_clear_m']}; backend {s['backend']}"
              f"{' EMULATED' if s['emulated'] else ''}")
        sys.exit(0)
s = seen.get("s")
print(f"not ready in {timeout:g} s: last state {json.dumps(s)[:600] if s else 'none'}")
sys.exit(1)
EOF
}

others="$(probe look)"
[ "${others:-1}" -eq 0 ] || { say "REFUSED: domain $ROS_DOMAIN_ID already has a /hive/perception/state publisher"; fail; }

setsid "$PY" -m hive_car_stack.perception_node --params "$OUT/perception-params.json" >"$OUT/node.log" 2>&1 &
PGID=$!
printf 'PERCEPTION_PGID=%s\nPERCEPTION_ROBOT=%s\nPERCEPTION_DIR=%s\nPERCEPTION_DOMAIN=%s\n' "$PGID" "$ROBOT" "$OUT" \
  "$ROS_DOMAIN_ID" >"$CURRENT"
say "started (pgid $PGID, log $OUT/node.log)"
if msg="$(probe ready "$PGID" "$READY_TIMEOUT_S")"; then
  grep -E "driver:|detector" "$OUT/node.log" | sed 's/^/[perception]   /'
  say "$msg"
  echo "PERCEPTION: UP"
  exit 0
fi
say "$msg"
tail -n 25 "$OUT/node.log" | sed 's/^/[perception]   /'
bash "$HERE/perception_down.sh" "$ROBOT" >/dev/null 2>&1
fail
