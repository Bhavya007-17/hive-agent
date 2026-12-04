#!/usr/bin/env bash
# Stop the B2 perception node(s) started by scripts/perception_up.sh, with the B3 behaviour node and visual
# odometry beside each: one robot, or every one with a state file.
#
#   scripts/perception_down.sh [<robot_id>]
#
# SIGINT to the node's process group, then TERM, then KILL (5 s each). The camera driver's runtime parameters stay
# as the node set them (they are gone when the car reboots). Last line: PERCEPTION DOWN: <robots> or nothing to stop.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="$(dirname "$HERE")/runs/perception"
files=()
if [ "$#" -ge 1 ]; then
  files=("$STATE_DIR/$1.env")
else
  for f in "$STATE_DIR"/*.env; do [ -f "$f" ] && files+=("$f"); done
fi
stopped=()
for f in "${files[@]}"; do
  [ -f "$f" ] || continue
  PERCEPTION_PGID=""; PERCEPTION_ROBOT=""; VO_PGID=""; BEHAVIOR_PGID=""
  # shellcheck disable=SC1090
  source "$f"
  # B3: the behaviour node first (it stops a running behaviour on its way out), then the odometry, then perception
  for pgid in "$BEHAVIOR_PGID" "$VO_PGID" "$PERCEPTION_PGID"; do
    if [ -n "$pgid" ] && kill -0 -- "-$pgid" 2>/dev/null; then
      for sig in INT TERM KILL; do
        kill -"$sig" -- "-$pgid" 2>/dev/null
        for _ in $(seq 50); do kill -0 -- "-$pgid" 2>/dev/null || break 2; sleep 0.1; done
      done
    fi
  done
  rm -f "$f"
  stopped+=("${PERCEPTION_ROBOT:-?}")
done
if [ "${#stopped[@]}" -eq 0 ]; then echo "PERCEPTION DOWN: nothing to stop"; else echo "PERCEPTION DOWN: ${stopped[*]}"; fi
