#!/usr/bin/env bash
# Stop the nav stack scripts/nav_up.sh started (runs/nav/current.env): SIGINT to its process group, then TERM,
# then KILL. Nav2 stops publishing /hive/cmd_vel_nav, so the cmd guard's deadman ends any nav motion.
# Last line: NAV STACK: DOWN (also when nothing was running). Exit status: 0.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CURRENT="$ROOT/runs/nav/current.env"
if [ -f "$CURRENT" ]; then
  # shellcheck disable=SC1090
  source "$CURRENT"
  for sig in INT TERM KILL; do
    kill -0 -- "-${NAV_PGID:-0}" 2>/dev/null || break
    kill "-$sig" -- "-$NAV_PGID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 -- "-$NAV_PGID" 2>/dev/null || break; sleep 0.5; done
    [ "$sig" = KILL ] && echo "[nav] the stack ignored INT and TERM: SIGKILL"
  done
  rm -f "$CURRENT"
  echo "[nav] stopped the nav stack of ${NAV_ROBOT:-?} (log ${NAV_DIR:-?}/launch.log)"
fi
echo "NAV STACK: DOWN"
