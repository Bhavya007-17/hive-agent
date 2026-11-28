#!/usr/bin/env bash
# Stop the nav stack scripts/nav_up.sh started for one car (runs/nav/<robot_id>.env), or every one it started
# without an argument (also a legacy runs/nav/current.env): SIGINT to its process group, then TERM, then KILL.
# Nav2 stops publishing, so the cmd guard's nav deadman ends any nav motion. A tracked car's peer localizer is not
# touched (scripts/track_down.sh).
#
#   scripts/nav_down.sh [<robot_id>]
#
# Last line: NAV STACK: DOWN (also when nothing was running). Exit status: 0, 2 usage.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="$ROOT/runs/nav"
[ $# -eq 0 ] || { [ $# -eq 1 ] && [ "${1#-}" = "$1" ]; } || { echo "usage: nav_down.sh [<robot_id>]" >&2; exit 2; }
if [ $# -eq 1 ]; then files=("$STATE_DIR/$1.env"); else files=("$STATE_DIR"/*.env); fi
for current in "${files[@]}"; do
  [ -f "$current" ] || continue
  NAV_PGID=""; NAV_ROBOT=""; NAV_DIR=""
  # shellcheck disable=SC1090
  source "$current"
  for sig in INT TERM KILL; do
    kill -0 -- "-${NAV_PGID:-0}" 2>/dev/null || break
    kill "-$sig" -- "-$NAV_PGID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 -- "-$NAV_PGID" 2>/dev/null || break; sleep 0.5; done
    [ "$sig" = KILL ] && echo "[nav] the stack of ${NAV_ROBOT:-?} ignored INT and TERM: SIGKILL"
  done
  rm -f "$current"
  echo "[nav] stopped the nav stack of ${NAV_ROBOT:-?} (log ${NAV_DIR:-?}/launch.log)"
done
echo "NAV STACK: DOWN"
