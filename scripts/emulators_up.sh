#!/usr/bin/env bash
# Start the emulated cars of the laptop profile (not hardware):
#   - the world process: one rclpy context per car in the car's own ROS domain, plus the control
#     domain (test scripts only; no rosbridge is ever started there);
#   - one rosbridge per car on the car's port, bound to 127.0.0.1, as on the desktop.
#
#   scripts/emulators_up.sh [--regression-on-desktop]
#
# Domains, ports and topics come from the emulator config (fleet.laptop.yaml, robots/, arena/),
# never from literals here. On profile desktop the script refuses unless --regression-on-desktop is
# given: the emulator may run there only for regression tests, never next to a real car.
#
# It refuses to start when an emulator it started is still alive, when a rosbridge port of the
# fleet is already listening, or when a car domain already has a subscriber on the car's command
# topic (a real car or another emulator lives there). It is UP only when the control channel
# answers, every rosbridge port listens, every car's command subscriber is visible in its domain
# and through its rosbridge. Otherwise it prints the last log lines and stops what it started.
#
# State: runs/emulators/<timestamp>/ (config.json, logs) and runs/emulators/current.env (the
# process groups, read by scripts/emulators_down.sh). Last line: EMULATORS: UP or EMULATORS: FAIL.
# Exit status: 0 up, 1 fail, 2 usage.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
PY="$ROOT/.venv/bin/python"
STATE_DIR="$ROOT/runs/emulators"
CURRENT="$STATE_DIR/current.env"
MARKER='hive_car_emulator\.world|rosbridge|rosapi'
READY_TRIES=40

say() { echo "[emulators] $*"; }
verdict_fail() { echo "EMULATORS: FAIL"; exit 1; }

REGRESSION=0
while [ $# -gt 0 ]; do
  case "$1" in
    --regression-on-desktop) REGRESSION=1; shift ;;
    -h|--help) sed -n '2,22p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "usage: emulators_up.sh [--regression-on-desktop]" >&2; exit 2 ;;
  esac
done

port_listening() { ss -ltn 2>/dev/null | grep -qE "[:.]$1[[:space:]]"; }
group_alive() { pgrep -g "$1" -f "$MARKER" >/dev/null 2>&1; }

STARTED=""
UP=0
stop_started() {
  local entry pgid sig
  for entry in $STARTED; do
    pgid="${entry%%:*}"
    # right after `setsid ... &` a live child may not have made its process group yet: wait for it (2 s at most)
    for _ in $(seq 1 20); do
      kill -0 -- "-$pgid" 2>/dev/null && break
      kill -0 "$pgid" 2>/dev/null || break
      sleep 0.1
    done
    for sig in INT TERM KILL; do
      kill -0 -- "-$pgid" 2>/dev/null || break
      kill "-$sig" -- "-$pgid" 2>/dev/null || true
      for _ in $(seq 1 20); do
        kill -0 -- "-$pgid" 2>/dev/null || break
        sleep 0.5
      done
    done
  done
  STARTED=""
}
on_exit() { [ "$UP" -eq 1 ] || stop_started; }
trap on_exit EXIT

# --- 1. profile and lints --------------------------------------------------------------------------
[ -x "$PY" ] || { say "no $PY: create the venv first (CLAUDE.md)"; verdict_fail; }
profile="$("$PY" "$HERE/fleet.py" profile 2>&1)" || { say "fleet profile not resolvable: $profile"; verdict_fail; }
say "profile HIVE_FLEET=$profile  RMW=$RMW_IMPLEMENTATION  (emulated cars: nothing started here is hardware)"
if [ "$profile" != "laptop" ]; then
  if [ "$REGRESSION" -ne 1 ]; then
    say "REFUSED: profile $profile. The emulated cars belong to profile laptop; on the desktop they may run"
    say "only for regression tests: scripts/emulators_up.sh --regression-on-desktop"
    verdict_fail
  fi
  say "profile $profile with --regression-on-desktop: emulator regression run, not the real cars"
fi
for lint in fleet body arena; do
  say "\$ python scripts/$lint.py lint"
  "$PY" "$HERE/$lint.py" lint || { say "$lint lint failed: fix it before starting the emulators"; verdict_fail; }
done

# --- 2. refuse to start twice ----------------------------------------------------------------------
if [ -f "$CURRENT" ]; then
  recorded="$(sed -n 's/^EMULATORS_GROUPS="\([0-9a-z: ]*\)"$/\1/p' "$CURRENT")"
  for entry in $recorded; do
    if group_alive "${entry%%:*}"; then
      say "REFUSED: an emulator started earlier is still alive (process group ${entry%%:*}, $CURRENT)."
      say "Stop it first: scripts/emulators_down.sh"
      verdict_fail
    fi
  done
  say "note: $CURRENT names no live process group (stale); it will be replaced"
fi

# --- 3. the config ---------------------------------------------------------------------------------
RUN_DIR="$STATE_DIR/$(date +%Y%m%dT%H%M%S)"
mkdir -p "$RUN_DIR"
CONFIG="$RUN_DIR/config.json"
say "\$ python scripts/emulator_config.py --out $CONFIG"
"$PY" "$HERE/emulator_config.py" --out "$CONFIG" || { say "the emulator config was refused"; verdict_fail; }

# One line per car: id, domain, rosbridge port, command topic, the topics it serves (comma separated).
mapfile -t CARS < <("$PY" - "$CONFIG" <<'EOF'
import json
import sys

config = json.load(open(sys.argv[1], encoding="utf-8"))
for car in config["cars"]:
    facts = car["facts"]
    value = lambda key: facts.get(key, {}).get("value")
    topics = [value("drive.cmd_topic")] + list(value("drive.debug_topics") or [])
    topics += [value(f"{group}.topic") for group in ("lidar", "camera", "gripper") if value(f"{group}.topic")]
    print(car["id"], car["domain_id"], car["rosbridge_port"], value("drive.cmd_topic"), ",".join(topics))
EOF
)
[ "${#CARS[@]}" -ge 1 ] || { say "the emulator config names no car"; verdict_fail; }

# --- 4. refuse to start next to anything that already lives there ----------------------------------
cmd_subscriber() {   # the graph_probe line of topic $2 in domain $1 when it has a subscriber; status 2 = query failed
  local out
  out="$("$PY" "$HERE/graph_probe.py" "$1" --wait 2 2>&1)" || { echo "$out"; return 2; }
  grep -E "^$2 .* subs=[1-9]" <<<"$out" || true
}
for row in "${CARS[@]}"; do
  read -r car domain port cmd _ <<<"$row"
  if port_listening "$port"; then
    say "REFUSED: port $port (rosbridge of $car) is already listening"; verdict_fail
  fi
  seen="$(cmd_subscriber "$domain" "$cmd")" || { say "cannot query ROS domain $domain: $seen"; verdict_fail; }
  if [ -n "$seen" ]; then
    say "REFUSED: ROS domain $domain ($car) already has a subscriber on $cmd: a car or another emulator lives there"
    echo "$seen"
    verdict_fail
  fi
done

# --- 5. start ---------------------------------------------------------------------------------------
say "starting the world process (log: $RUN_DIR/world.log)"
PYTHONPATH="$ROOT/hive_car_emulator${PYTHONPATH:+:$PYTHONPATH}" \
  setsid "$PY" -m hive_car_emulator.world --config "$CONFIG" >"$RUN_DIR/world.log" 2>&1 &
STARTED="$!:world"
for row in "${CARS[@]}"; do
  read -r car domain port _ _ <<<"$row"
  say "starting the rosbridge of $car: domain $domain, ws://127.0.0.1:$port (log: $RUN_DIR/rosbridge_$car.log)"
  (  # the emulated car's environment is the laptop fleet's (scripts/ros_env.sh), also with --regression-on-desktop
    export HIVE_FLEET=laptop
    # shellcheck source=scripts/ros_env.sh
    source "$HERE/ros_env.sh" "$car" || exit 1
    [ "$ROS_DOMAIN_ID" = "$domain" ] || { echo "ros_env.sh gave $car domain $ROS_DOMAIN_ID, the config $domain"; exit 1; }
    # B3: then the workspace install, as car_bridges_up.sh on the desktop: the bridge must know the agent machine's
    # service types (hive_interfaces/srv/FleetControl of /hive/behavior/start)
    if [ -f "${HIVE_WS:-$HOME/hive_ws}/install/setup.bash" ]; then
      set +u; source "${HIVE_WS:-$HOME/hive_ws}/install/setup.bash"; set -u
    fi
    export PATH="$ROOT/.venv/bin:$PATH"  # the bridge's #!/usr/bin/env python3: the venv's, as fleet_up.sh
    exec setsid ros2 launch rosbridge_server rosbridge_websocket_launch.xml "port:=$port" address:=127.0.0.1
  ) >"$RUN_DIR/rosbridge_$car.log" 2>&1 &
  STARTED="$STARTED $!:rosbridge"
done

# --- 6. wait until everything answers --------------------------------------------------------------
bridge_sees() {   # does the rosbridge at $1 list topic $2?
  "$PY" - "$HERE" "$1" "$2" <<'EOF' >/dev/null 2>&1
import sys

sys.path.insert(0, sys.argv[1])
import rosbridge_probe

with rosbridge_probe.RosbridgeClient(sys.argv[2]) as client:
    sys.exit(0 if sys.argv[3] in client.topics() else 1)
EOF
}
all_ready() {
  local row car domain port cmd seen
  "$PY" "$HERE/emu_ctl.py" --timeout 2 ping >/dev/null 2>&1 || { WAITING="the control channel"; return 1; }
  for row in "${CARS[@]}"; do
    read -r car domain port cmd _ <<<"$row"
    port_listening "$port" || { WAITING="port $port ($car)"; return 1; }
    seen="$(cmd_subscriber "$domain" "$cmd")" || { WAITING="a graph query in domain $domain"; return 1; }
    [ -n "$seen" ] || { WAITING="the $cmd subscriber of $car in domain $domain"; return 1; }
    bridge_sees "ws://127.0.0.1:$port" "$cmd" || { WAITING="$cmd through the rosbridge of $car"; return 1; }
  done
}
ready=0
died=""
WAITING="nothing yet"
for _ in $(seq 1 "$READY_TRIES"); do
  for entry in $STARTED; do
    # the pid first: right after `setsid ... &` the child may not have made its process group yet
    kill -0 "${entry%%:*}" 2>/dev/null || kill -0 -- "-${entry%%:*}" 2>/dev/null || died="${entry##*:} (process group ${entry%%:*})"
  done
  [ -z "$died" ] || break
  if all_ready; then ready=1; break; fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  if [ -n "$died" ]; then say "$died exited during start"; else say "timed out waiting for $WAITING"; fi
  for log in "$RUN_DIR"/*.log; do
    say "last lines of $log:"
    tail -8 "$log"
  done
  verdict_fail
fi

# --- 7. record and report --------------------------------------------------------------------------
ports=""
for row in "${CARS[@]}"; do read -r _ _ port _ _ <<<"$row"; ports="$ports $port"; done
{
  echo "# written by scripts/emulators_up.sh, read by scripts/emulators_down.sh"
  echo "EMULATORS_RUN_DIR=\"$RUN_DIR\""
  echo "EMULATORS_GROUPS=\"$STARTED\""
  echo "EMULATORS_PORTS=\"${ports# }\""
} >"$CURRENT"
UP=1
grep -m1 "emulated cars up" "$RUN_DIR/world.log" | tr '|' '\n' | sed 's/^ */[emulators] world: /'
printf '%-14s %-7s %-22s %s\n' "emulated car" "domain" "rosbridge" "topics"
for row in "${CARS[@]}"; do
  read -r car domain port _ topics <<<"$row"
  printf '%-14s %-7s %-22s %s\n' "$car" "$domain" "ws://127.0.0.1:$port" "${topics//,/ }"
done
say "process groups: $STARTED   logs: $RUN_DIR   stop: scripts/emulators_down.sh"
echo "EMULATORS: UP"
