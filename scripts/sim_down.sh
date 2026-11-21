#!/usr/bin/env bash
# Stop what scripts/sim_up.sh started (runs/sim/current.env): the simulation's and the rosbridge's process groups
# (SIGINT, then TERM, then KILL), then any Gazebo process left of the robot's partition (GZ_PARTITION=<robot_id>
# in its environment; gz sim can outlive its launch). DOWN only when nothing of it is alive and the port is closed.
#
#   scripts/sim_down.sh
#
# Last line: SIM: DOWN or SIM: FAIL. Exit status: 0 down, 1 fail, 2 usage.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
CURRENT="$ROOT/runs/sim/current.env"

say() { echo "[sim] $*"; }
[ $# -eq 0 ] || { echo "usage: sim_down.sh" >&2; exit 2; }

port_listening() { ss -ltn 2>/dev/null | grep -qE "[:.]$1[[:space:]]"; }
gz_of_partition() {
  local pid
  for pid in $(pgrep -f 'gz sim' 2>/dev/null); do
    tr '\0' '\n' <"/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$1" && echo "$pid"
  done
}

if [ ! -f "$CURRENT" ]; then
  say "no $CURRENT: nothing was started by scripts/sim_up.sh, nothing to stop"
  echo "SIM: DOWN"
  exit 0
fi
robot="$(sed -n 's/^SIM_ROBOT="\([a-z0-9_]*\)"$/\1/p' "$CURRENT")"
groups="$(sed -n 's/^SIM_GROUPS="\([0-9a-z_: ]*\)"$/\1/p' "$CURRENT")"
port="$(sed -n 's/^SIM_PORT="\([0-9]*\)"$/\1/p' "$CURRENT")"
if [ -z "$robot" ] || [ -z "$groups" ] || [ -z "$port" ]; then
  say "$CURRENT lacks SIM_ROBOT / SIM_GROUPS / SIM_PORT lines this script can read; not guessing what to stop"
  echo "SIM: FAIL"
  exit 1
fi

for entry in $groups; do
  pgid="${entry%%:*}"
  for sig in INT TERM KILL; do
    kill -0 -- "-$pgid" 2>/dev/null || break
    say "${entry##*:} (process group $pgid): SIG$sig"
    kill "-$sig" -- "-$pgid" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 -- "-$pgid" 2>/dev/null || break; sleep 0.5; done
  done
done
for pid in $(gz_of_partition "$robot"); do
  say "Gazebo pid $pid of partition $robot outlived its launch: SIGKILL"
  kill -KILL "$pid" 2>/dev/null || true
done

failed=0
for entry in $groups; do
  kill -0 -- "-${entry%%:*}" 2>/dev/null && { say "process group ${entry%%:*} is still alive"; failed=1; }
done
sleep 1
[ -z "$(gz_of_partition "$robot")" ] || { say "Gazebo of partition $robot is still alive"; failed=1; }
for _ in $(seq 1 10); do port_listening "$port" || break; sleep 0.5; done
port_listening "$port" && { say "port $port still listens"; failed=1; }
if [ "$failed" -ne 0 ]; then echo "SIM: FAIL"; exit 1; fi
rm -f "$CURRENT"
echo "SIM: DOWN"
