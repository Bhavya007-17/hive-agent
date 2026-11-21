#!/usr/bin/env bash
# Build the ROS 2 packages of the HIVE workspace into ~/hive_ws (build/ install/ log/).
#
#   scripts/build_ws.sh            hive_interfaces + hive_fake_robots + the three agent packages
#   scripts/build_ws.sh hive       only hive_interfaces + hive_fake_robots (the Hive-side baseline)
#   scripts/build_ws.sh agent      only hive_agent + hive_car_stack + hive_car_emulator
#   scripts/build_ws.sh sim        only synapse_sim from $SYNAPSE (ext/synapse): the sim robot sim_amr_01 (Phase A5)
#
# colcon is given explicit base paths (src/hive/ros and src/agent) instead of crawling all of src/:
# src/hive may contain node_modules, and nothing under knowledge/cache (car repos) is ever built.
# Hive's own ros/build.sh is not used here: it copies the packages into <ws>/src, which would
# duplicate them next to src/hive/ros.
set -euo pipefail

HIVE_WS="${HIVE_WS:-$HOME/hive_ws}"
what="${1:-all}"
case "$what" in
  all)   bases=(src/hive/ros src/agent); pkgs=(hive_interfaces hive_fake_robots hive_agent hive_car_stack hive_car_emulator) ;;
  hive)  bases=(src/hive/ros);           pkgs=(hive_interfaces hive_fake_robots) ;;
  agent) bases=(src/agent);              pkgs=(hive_agent hive_car_stack hive_car_emulator) ;;
  sim)   bases=(ext/synapse/ros2_ws/src/synapse_sim); pkgs=(synapse_sim) ;;
  *) echo "usage: $0 [all|hive|agent|sim]" >&2; exit 2 ;;
esac

if [ -n "${VIRTUAL_ENV:-}" ]; then
  echo "build_ws: deactivate the venv first (colcon must use the system python)" >&2
  exit 1
fi

set +u; source /opt/ros/jazzy/setup.bash; set -u
cd "$HIVE_WS"
colcon build --base-paths "${bases[@]}" --packages-select "${pkgs[@]}"
echo "build_ws: built ${pkgs[*]} into $HIVE_WS/install"
