#!/usr/bin/env bash
# Stop the cmd guards that scripts/car_stack_up.sh started.
#
#   scripts/car_stack_down.sh
#
# Reads runs/car_stack/current.env and stops each recorded process group: SIGINT first (the guard sends its exit
# zeros when it was not silent, then exits), then TERM, then KILL. A KILL is said loudly: after it the car keeps its
# last command. A group is only signalled while it still holds a cmd guard process (after a reboot the number may
# belong to something else). Then it shows that the groups are gone and prints the last line of each guard's log.
# Running it with nothing up is not an error.
# Last line: CAR STACK: DOWN or CAR STACK: FAIL. Exit status: 0 down, 1 fail, 2 usage.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
CURRENT="$ROOT/runs/car_stack/current.env"
MARKER='hive_car_stack\.cmd_guard'

say() { echo "[car_stack] $*"; }
[ $# -eq 0 ] || { echo "usage: car_stack_down.sh" >&2; exit 2; }

group_alive() { pgrep -g "$1" -f "$MARKER" >/dev/null 2>&1; }

if [ ! -f "$CURRENT" ]; then
  say "no $CURRENT: nothing was started by scripts/car_stack_up.sh, nothing to stop"
  echo "CAR STACK: DOWN"
  exit 0
fi
groups="$(sed -n 's/^CAR_STACK_GROUPS="\([0-9a-z_: ]*\)"$/\1/p' "$CURRENT")"
run_dir="$(sed -n 's/^CAR_STACK_RUN_DIR="\(.*\)"$/\1/p' "$CURRENT")"
if [ -z "$groups" ]; then
  say "$CURRENT has no CAR_STACK_GROUPS line this script can read; not guessing what to stop"
  echo "CAR STACK: FAIL"
  exit 1
fi

for entry in $groups; do
  pgid="${entry%%:*}"
  car="${entry##*:}"
  if ! group_alive "$pgid"; then
    say "$car (process group $pgid): already gone"
    continue
  fi
  for sig in INT TERM KILL; do
    group_alive "$pgid" || break
    say "$car (process group $pgid): SIG$sig"
    [ "$sig" = KILL ] \
      && say "WARNING: the guard of $car ignored INT and TERM; after SIGKILL its car keeps its last command"
    kill "-$sig" -- "-$pgid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 -- "-$pgid" 2>/dev/null || break
      sleep 0.5
    done
  done
done

failed=0
for entry in $groups; do
  pgid="${entry%%:*}"
  car="${entry##*:}"
  if kill -0 -- "-$pgid" 2>/dev/null && group_alive "$pgid"; then
    say "process group $pgid ($car) is still alive:"
    pgrep -g "$pgid" -a
    failed=1
  fi
  log="$run_dir/$car.guard.log"
  [ -f "$log" ] && say "$car: last line of its log: $(tail -1 "$log")"
done
alive="$(for e in $groups; do group_alive "${e%%:*}" && echo x; done | grep -c x)"
say "after stop: recorded guards alive: $alive; guard processes on this machine: $(pgrep -fc "$MARKER")"

if [ "$failed" -ne 0 ]; then echo "CAR STACK: FAIL"; exit 1; fi
rm -f "$CURRENT"
echo "CAR STACK: DOWN"
