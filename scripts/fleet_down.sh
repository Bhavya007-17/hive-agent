#!/usr/bin/env bash
# Stop the agent fleet scripts/fleet_up.sh started: zero twists first, then everything else.
#
#   scripts/fleet_down.sh
#
# 1. SIGTERM to every instance: each ends its goal (reported as exit), sends estop + a zero timed_move through
#    its car's AgenticROS server, closes the server and exits (waited for up to 20 s, then KILL, said loudly).
# 2. The supervisor and the Hive rosbridge (TERM, then KILL).
# 3. scripts/car_stack_down.sh (each guard sends its zeros on exit), then on the desktop scripts/car_bridges_down.sh
#    and on the laptop scripts/emulators_down.sh.
# 4. Shown: the groups are gone, port 9090 is closed and no /<robot>/execute_skill server is left in the Hive
#    domain. Running it with nothing up is not an error.
# Last line: FLEET: DOWN or FLEET: FAIL. Exit status: 0 down, 1 fail, 2 usage.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
CURRENT="$ROOT/runs/fleet/current.env"
say() { echo "[fleet] $*"; }
[ $# -eq 0 ] || { echo "usage: fleet_down.sh" >&2; exit 2; }
port_listening() { ss -ltn 2>/dev/null | grep -qE "[:.]$1[[:space:]]"; }
if [ ! -f "$CURRENT" ]; then
  say "no $CURRENT: nothing was started by scripts/fleet_up.sh, nothing to stop"
  echo "FLEET: DOWN"
  exit 0
fi
read_var() { sed -n "s/^$1=\"\\(.*\\)\"\$/\\1/p" "$CURRENT"; }
groups="$(read_var FLEET_GROUPS)"
cars="$(read_var FLEET_CARS)"
emus="$(read_var FLEET_EMULATORS)"
bridges="$(read_var FLEET_CAR_BRIDGES)"
profile="$(read_var FLEET_PROFILE)"
failed=0

stop_group() {  # pgid kind wait_s
  local pgid="$1" kind="$2" wait_s="$3" sig
  kill -0 -- "-$pgid" 2>/dev/null || { say "$kind (group $pgid): already gone"; return; }
  for sig in TERM KILL; do
    kill "-$sig" -- "-$pgid" 2>/dev/null || true
    for _ in $(seq 1 $((wait_s * 4))); do kill -0 -- "-$pgid" 2>/dev/null || break; sleep 0.25; done
    if ! kill -0 -- "-$pgid" 2>/dev/null; then say "$kind (group $pgid): stopped by $sig"; return; fi
    [ "$sig" = KILL ] || say "WARNING: $kind (group $pgid) still alive after TERM + ${wait_s} s: KILL (no exit stop)"
  done
  say "FAIL: $kind (group $pgid) survived KILL"; failed=1
}

# instances first, all at once (each sends its own zeros), then wait
for entry in $groups; do
  case "${entry##*:}" in instance_*) kill -TERM -- "-${entry%%:*}" 2>/dev/null || true ;; esac
done
for entry in $groups; do
  case "${entry##*:}" in instance_*) stop_group "${entry%%:*}" "${entry##*:}" 20 ;; esac
done
for entry in $groups; do
  case "${entry##*:}" in instance_*) ;; *) stop_group "${entry%%:*}" "${entry##*:}" 5 ;; esac
done
if [ "$cars" = 1 ]; then
  bash "$HERE/car_stack_down.sh" | sed 's/^/[fleet]   /'; [ "${PIPESTATUS[0]}" -eq 0 ] || failed=1
fi
if [ "$bridges" = 1 ] && [ "$profile" = desktop ]; then
  bash "$HERE/car_bridges_down.sh" | sed 's/^/[fleet]   /'; [ "${PIPESTATUS[0]}" -eq 0 ] || failed=1
fi
if [ "$emus" = 1 ] && [ "$profile" = laptop ]; then
  bash "$HERE/emulators_down.sh" | sed 's/^/[fleet]   /'; [ "${PIPESTATUS[0]}" -eq 0 ] || failed=1
fi
port_listening 9090 && { say "FAIL: port 9090 still listens"; failed=1; }
robots="$(sed -n 's/^FLEET_PIDS="\(.*\)"$/\1/p' "$CURRENT" | tr ' ' '\n' | sed 's/:.*//' | tr '\n' ' ')"
if [ -n "${robots// /}" ]; then
  (
    # shellcheck source=scripts/ros_local_env.sh
    source "$HERE/ros_local_env.sh"
    set +u; source "${HIVE_WS:-$HOME/hive_ws}/install/setup.bash"; set -u
    domain="$(python3 "$HERE/fleet_probe.py" plan | sed -n 's/^HIVE_DOMAIN_ID=//p')"
    [ -n "$domain" ] || exit 2
    export ROS_DOMAIN_ID="$domain"
    export PATH="$ROOT/.venv/bin:$PATH"
    # shellcheck disable=SC2086
    python3 "$HERE/fleet_probe.py" servers $robots --expect 0
  ) | sed 's/^/[fleet]   /'
  [ "${PIPESTATUS[0]}" -eq 0 ] || { say "FAIL: an execute_skill server is still on the Hive domain"; failed=1; }
fi
rm -f "$CURRENT"
[ "$failed" -eq 0 ] && echo "FLEET: DOWN" || echo "FLEET: FAIL"
exit "$failed"
