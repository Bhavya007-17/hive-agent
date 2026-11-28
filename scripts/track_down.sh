#!/usr/bin/env bash
# Stop the peer localizer scripts/track_up.sh started for one tracked car (runs/track/<tracked>.env), or for every
# tracked car without an argument: SIGINT to its process group, then TERM, then KILL. On SIGINT or SIGTERM the
# localizer sends one zero to the guard's nav input if it forwarded motion within 0.5 s; its TF and pose stop, so the
# tracked car's Nav2 aborts and the guard's nav deadman ends any motion.
#
#   scripts/track_down.sh [<tracked>]
#
# Last line: TRACK: DOWN (also when nothing was running). Exit status: 0, 2 usage.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="$ROOT/runs/track"
[ $# -eq 0 ] || { [ $# -eq 1 ] && [ "${1#-}" = "$1" ]; } || { echo "usage: track_down.sh [<tracked>]" >&2; exit 2; }
if [ $# -eq 1 ]; then files=("$STATE_DIR/$1.env"); else files=("$STATE_DIR"/*.env); fi
for current in "${files[@]}"; do
  [ -f "$current" ] || continue
  TRACK_PGID=""; TRACK_ROBOT=""; TRACK_DIR=""
  # shellcheck disable=SC1090
  source "$current"
  for sig in INT TERM KILL; do
    kill -0 -- "-${TRACK_PGID:-0}" 2>/dev/null || break
    kill "-$sig" -- "-$TRACK_PGID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 -- "-$TRACK_PGID" 2>/dev/null || break; sleep 0.5; done
    [ "$sig" = KILL ] && echo "[track] the peer localizer of ${TRACK_ROBOT:-?} ignored INT and TERM: SIGKILL"
  done
  rm -f "$current"
  echo "[track] stopped the peer localizer of ${TRACK_ROBOT:-?} (log ${TRACK_DIR:-?}/localizer.log)"
done
echo "TRACK: DOWN"
