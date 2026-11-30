#!/usr/bin/env bash
# Stop the car bridges scripts/car_bridges_up.sh started (desktop, Phase A12): each process group gets INT, then TERM,
# then KILL; then their ports must be closed. Running it with nothing up is not an error.
#
#   scripts/car_bridges_down.sh
#
# Tests only, printed loudly when set: HIVE_FLEET_ROOT (the state lives under it, as for car_bridges_up.sh).
# Last line: CAR BRIDGES: DOWN or CAR BRIDGES: FAIL. Exit status: 0 down, 1 fail, 2 usage.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
say() { echo "[car_bridges] $*"; }
[ $# -eq 0 ] || { echo "usage: car_bridges_down.sh" >&2; exit 2; }
FLEET_ROOT="$ROOT"
if [ -n "${HIVE_FLEET_ROOT-}" ]; then
  say "TEST OVERRIDE: HIVE_FLEET_ROOT=$HIVE_FLEET_ROOT (the state of a test, not the repo's)"
  FLEET_ROOT="$HIVE_FLEET_ROOT"
fi
CURRENT="$FLEET_ROOT/runs/car_bridges/current.env"
port_listening() { ss -ltn 2>/dev/null | grep -qE "[:.]$1[[:space:]]"; }
if [ ! -f "$CURRENT" ]; then
  say "no $CURRENT: nothing was started by scripts/car_bridges_up.sh, nothing to stop"
  echo "CAR BRIDGES: DOWN"
  exit 0
fi
read_var() { sed -n "s/^$1=\"\\(.*\\)\"\$/\\1/p" "$CURRENT"; }
groups="$(read_var CAR_BRIDGES_GROUPS)"
ports="$(read_var CAR_BRIDGES_PORTS)"
failed=0
for entry in $groups; do
  pgid="${entry%%:*}" car="${entry##*:}"
  if ! kill -0 -- "-$pgid" 2>/dev/null; then say "$car (group $pgid): already gone"; continue; fi
  gone=0
  for sig in INT TERM KILL; do
    kill "-$sig" -- "-$pgid" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 -- "-$pgid" 2>/dev/null || break; sleep 0.25; done
    if ! kill -0 -- "-$pgid" 2>/dev/null; then say "$car (group $pgid): stopped by $sig"; gone=1; break; fi
  done
  [ "$gone" -eq 1 ] || { say "FAIL: $car (group $pgid) survived KILL"; failed=1; }
done
for port in $ports; do
  closed=0
  for _ in $(seq 1 20); do port_listening "$port" || { closed=1; break; }; sleep 0.25; done
  [ "$closed" -eq 1 ] || { say "FAIL: port $port still listens"; failed=1; }
done
rm -f "$CURRENT"
[ "$failed" -eq 0 ] && echo "CAR BRIDGES: DOWN" || echo "CAR BRIDGES: FAIL"
exit "$failed"
