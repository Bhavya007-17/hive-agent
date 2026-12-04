#!/usr/bin/env bash
# Phase B2 step 5: scripts/perception_capture.py in the robot's ROS domain (ros_env.sh, the workspace overlay).
#   scripts/perception_capture.sh <robot_id> --out DIR [--n 32] [--max-s 900] [--no-driver]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
[ "$#" -ge 1 ] && [ "${1#-}" = "$1" ] || { echo "usage: perception_capture.sh <robot_id> --out DIR [...]" >&2; exit 2; }
# shellcheck source=scripts/ros_env.sh
source "$HERE/ros_env.sh" "$1" || exit 1
set +u; source "${HIVE_WS:-$HOME/hive_ws}/install/setup.bash"; set -u
export PYTHONPATH="$ROOT/hive_car_stack:$ROOT/hive_agent:$HERE${PYTHONPATH:+:$PYTHONPATH}"
exec "$ROOT/.venv/bin/python" "$HERE/perception_capture.py" "$@"
