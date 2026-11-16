#!/usr/bin/env bash
# Stop the emulated cars that scripts/emulators_up.sh started (not hardware).
#
#   scripts/emulators_down.sh
#
# Reads runs/emulators/current.env, stops each recorded process group (INT, then TERM, then KILL),
# then shows that the groups are gone and the rosbridge ports closed. A recorded group is only
# signalled while it still holds an emulator or rosbridge process: after a reboot the number may
# belong to something else. Running it with nothing up is not an error.
# Last line: EMULATORS: DOWN or EMULATORS: FAIL. Exit status: 0 down, 1 fail, 2 usage.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
CURRENT="$ROOT/runs/emulators/current.env"
MARKER='hive_car_emulator\.world|rosbridge|rosapi'

say() { echo "[emulators] $*"; }
[ $# -eq 0 ] || { echo "usage: emulators_down.sh" >&2; exit 2; }

port_listening() { ss -ltn 2>/dev/null | grep -qE "[:.]$1[[:space:]]"; }
group_alive() { pgrep -g "$1" -f "$MARKER" >/dev/null 2>&1; }

if [ ! -f "$CURRENT" ]; then
  say "no $CURRENT: nothing was started by scripts/emulators_up.sh, nothing to stop"
  echo "EMULATORS: DOWN"
  exit 0
fi
groups="$(sed -n 's/^EMULATORS_GROUPS="\([0-9a-z: ]*\)"$/\1/p' "$CURRENT")"
ports="$(sed -n 's/^EMULATORS_PORTS="\([0-9 ]*\)"$/\1/p' "$CURRENT")"
if [ -z "$groups" ]; then
  say "$CURRENT has no EMULATORS_GROUPS line this script can read; not guessing what to stop"
  echo "EMULATORS: FAIL"
  exit 1
fi

for entry in $groups; do
  pgid="${entry%%:*}"
  kind="${entry##*:}"
  if ! group_alive "$pgid"; then
    say "$kind (process group $pgid): already gone"
    continue
  fi
  for sig in INT TERM KILL; do
    group_alive "$pgid" || break
    say "$kind (process group $pgid): SIG$sig"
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
  if kill -0 -- "-$pgid" 2>/dev/null && group_alive "$pgid"; then
    say "process group $pgid (${entry##*:}) is still alive:"
    pgrep -g "$pgid" -a
    failed=1
  fi
done
for _ in $(seq 1 10); do
  open=""
  for port in $ports; do port_listening "$port" && open="$open $port"; done
  [ -n "$open" ] || break
  sleep 0.5
done
if [ -n "$open" ]; then say "ports still listening:$open"; failed=1; fi
say "after stop: recorded process groups alive: $(for e in $groups; do group_alive "${e%%:*}" && echo x; done | grep -c x)," \
    "ports listening of [$ports]: $(for p in $ports; do port_listening "$p" && echo x; done | grep -c x)"

if [ "$failed" -ne 0 ]; then echo "EMULATORS: FAIL"; exit 1; fi
rm -f "$CURRENT"
echo "EMULATORS: DOWN"
