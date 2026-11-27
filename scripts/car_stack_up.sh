#!/usr/bin/env bash
# Start the cmd guard of every car of the active fleet profile, or of the cars named with --robot: one process per
# car, in that car's ROS domain, on this machine (contract G1). Each guard is the only publisher of ours on its car's
# /cmd_vel.
#
#   scripts/car_stack_up.sh [--robot ID]... [--no-floor]
#
# First every car is planned, and any refusal stops the script before anything starts: its ROS environment
# (scripts/ros_env.sh <id>: laptop scripts/ros_local_env.sh, desktop the fleet's car_rmw and the car's ip; it
# refuses a placeholder and an unset car_rmw),
# its guard params (scripts/car_params.py --root <fleet root> guard <id> [--no-floor] --out
# runs/car_stack/<timestamp>/<id>.guard.json)
# and a look at its domain (refused when a node named hive_cmd_guard is already there). It also refuses while a guard
# it started earlier is alive (runs/car_stack/current.env). Then each guard starts from source (.venv/bin/python,
# PYTHONPATH=hive_car_stack) in a process group of its own, its log in the run directory. UP only when every guard
# publishes /hive/guard_state in its domain (an rclpy probe, not the ros2 CLI) and is still alive; otherwise the last
# log lines are printed and everything started here is stopped (SIGINT, then TERM, then KILL).
#
# Tests only, printed loudly when set: HIVE_CAR_PARAMS_CMD replaces "python scripts/car_params.py";
# HIVE_FLEET_ROOT is the directory of the fleet files and .env (as for scripts/ros_env.sh).
#
# State: runs/car_stack/<timestamp>/ (params, logs) and runs/car_stack/current.env (read by car_stack_down.sh).
# Last line: CAR STACK: UP or CAR STACK: FAIL. Exit status: 0 up, 1 fail, 2 usage.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
STATE_DIR="$ROOT/runs/car_stack"
CURRENT="$STATE_DIR/current.env"
MARKER='hive_car_stack\.cmd_guard'
LOOK_S=2
READY_TIMEOUT_S=20

say() { echo "[car_stack] $*"; }
verdict_fail() { echo "CAR STACK: FAIL"; exit 1; }
usage() { echo "usage: car_stack_up.sh [--robot ID]... [--no-floor]" >&2; exit 2; }

REQUESTED=()
NO_FLOOR=()
while [ $# -gt 0 ]; do
  case "$1" in
    --robot) [ $# -ge 2 ] || usage; REQUESTED+=("$2"); shift 2 ;;
    --no-floor) NO_FLOOR=(--no-floor); shift ;;
    -h|--help) sed -n '2,22p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) usage ;;
  esac
done
cd "$ROOT" || verdict_fail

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
      [ "$sig" = KILL ] \
        && say "WARNING: the guard of ${entry##*:} ignored INT and TERM: SIGKILL, its car keeps its last command"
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
trap 'say "interrupted"; exit 1' INT TERM

# probe look <domain> <seconds>         nodes named hive_cmd_guard in the domain, and all nodes seen
# probe state <domain> <pid> <seconds>  the first /hive/guard_state document while process <pid> lives
# An rclpy context of its own in the caller's ROS environment; exit 0 answered, 1 timed out, 3 the process is gone.
probe() {
  "$PY" - "$@" <<'EOF'
import json
import os
import sys
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

command, domain = sys.argv[1], int(sys.argv[2])
context = rclpy.Context()
rclpy.init(context=context, domain_id=domain, args=[])
node = rclpy.create_node(f"car_stack_probe_{os.getpid()}", context=context, enable_rosout=False,
                         start_parameter_services=False)
try:
    if command == "look":
        deadline = time.monotonic() + float(sys.argv[3])
        while time.monotonic() < deadline:
            time.sleep(0.1)
        names = [name for name, _ in node.get_node_names_and_namespaces()]
        print(names.count("hive_cmd_guard"), len(names))
        sys.exit(0)
    pid, timeout = int(sys.argv[3]), float(sys.argv[4])
    docs = []
    qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                     history=HistoryPolicy.KEEP_LAST, depth=10)
    node.create_subscription(String, "/hive/guard_state", lambda msg: docs.append(msg.data), qos)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    deadline = time.monotonic() + timeout
    while not docs and time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            print(f"process {pid} exited before /hive/guard_state came")
            sys.exit(3)
        executor.spin_once(timeout_sec=0.1)
    if not docs:
        print(f"no /hive/guard_state in domain {domain} within {timeout:g} s")
        sys.exit(1)
    floor = json.loads(docs[0])["floor_mps"]
    print(docs[0])
    print("off (wheel_start_mps null)" if floor is None else f"{floor:g} m/s per wheel")
finally:
    node.destroy_node()
    context.try_shutdown()
EOF
}

# --- 1. profile, ROS, overrides ----------------------------------------------------------------------------------
[ -x "$PY" ] || { say "no $PY: create the venv first (CLAUDE.md)"; verdict_fail; }
FLEET_ROOT="$ROOT"
if [ -n "${HIVE_FLEET_ROOT-}" ]; then
  say "TEST OVERRIDE: HIVE_FLEET_ROOT=$HIVE_FLEET_ROOT (the fleet files of a test, not the repo's)"
  FLEET_ROOT="$HIVE_FLEET_ROOT"
fi
if [ -n "${HIVE_CAR_PARAMS_CMD-}" ]; then
  say "TEST OVERRIDE: HIVE_CAR_PARAMS_CMD=$HIVE_CAR_PARAMS_CMD (a stand-in, not scripts/car_params.py)"
  read -r -a PARAMS_CMD <<<"$HIVE_CAR_PARAMS_CMD"
else
  PARAMS_CMD=("$PY" "$HERE/car_params.py")
fi
profile="$("$PY" "$HERE/fleet.py" --root "$FLEET_ROOT" profile 2>&1)" \
  || { say "fleet profile not resolvable: $profile"; verdict_fail; }
case "$profile" in
  laptop)
    # shellcheck source=scripts/ros_local_env.sh
    source "$HERE/ros_local_env.sh"
    say "profile HIVE_FLEET=$profile  RMW=$RMW_IMPLEMENTATION (scripts/ros_local_env.sh): the cars are emulated" ;;
  *)
    set +u
    # shellcheck disable=SC1091
    source /opt/ros/jazzy/setup.bash
    set -u
    say "profile HIVE_FLEET=$profile  RMW per car: fleet.desktop.yaml car_rmw (scripts/ros_env.sh): the real cars" ;;
esac

# --- 2. the cars --------------------------------------------------------------------------------------------------
fleet_ids() {   # the robot ids of the active profile's fleet file, read and validated through scripts/fleet.py
  "$PY" - "$HERE" "$FLEET_ROOT" "$profile" <<'EOF'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import fleet

name = f"fleet.{sys.argv[3]}.yaml"
try:
    data = fleet.load_fleet(Path(sys.argv[2]) / name)
except fleet.FleetError as exc:
    sys.exit(f"{name}: {exc}")
problems = fleet.validate_fleet(data, sys.argv[3])
if problems:
    sys.exit(f"{name} does not validate ({len(problems)} problems): " + "; ".join(problems))
print("\n".join(robot["id"] for robot in data["robots"]))
EOF
}
known="$(fleet_ids 2>&1)" || { say "cannot list the robots: $known"; verdict_fail; }
mapfile -t KNOWN <<<"$known"
if [ "${#REQUESTED[@]}" -eq 0 ]; then
  CARS=("${KNOWN[@]}")
else
  CARS=()
  for car in "${REQUESTED[@]}"; do
    printf '%s\n' "${KNOWN[@]}" | grep -qxF -- "$car" \
      || { say "REFUSED: unknown robot id '$car' (fleet.$profile.yaml has: ${KNOWN[*]})"; verdict_fail; }
    printf '%s\n' "${CARS[@]}" | grep -qxF -- "$car" && { say "REFUSED: --robot $car given twice"; verdict_fail; }
    CARS+=("$car")
  done
fi
say "cars: ${CARS[*]}${NO_FLOOR[*]:+  (--no-floor: the per-wheel floor is off)}"

# --- 3. refuse to start twice -------------------------------------------------------------------------------------
if [ -f "$CURRENT" ]; then
  recorded="$(sed -n 's/^CAR_STACK_GROUPS="\([0-9a-z_: ]*\)"$/\1/p' "$CURRENT")"
  for entry in $recorded; do
    if group_alive "${entry%%:*}"; then
      say "REFUSED: a guard started earlier is still alive (${entry##*:}, process group ${entry%%:*}; $CURRENT)."
      say "Stop it first: scripts/car_stack_down.sh"
      verdict_fail
    fi
  done
  say "note: $CURRENT names no live guard (stale); it will be replaced"
fi

# --- 4. plan every car: environment, params, an empty domain -----------------------------------------------------
RUN_DIR="$STATE_DIR/$(date +%Y%m%dT%H%M%S)"
mkdir -p "$RUN_DIR"
declare -A DOMAIN
for car in "${CARS[@]}"; do
  lines="$(bash "$HERE/ros_env.sh" "$car" 2>&1)" \
    || { say "REFUSED: no ROS environment for $car: $lines"; verdict_fail; }
  DOMAIN[$car]="$(sed -n 's/^ROS_DOMAIN_ID=\([0-9]*\)$/\1/p' <<<"$lines")"
  [ -n "${DOMAIN[$car]}" ] || { say "REFUSED: ros_env.sh gave $car no ROS_DOMAIN_ID: $lines"; verdict_fail; }
  params="$RUN_DIR/$car.guard.json"
  say "\$ ${PARAMS_CMD[*]##*/} --root $FLEET_ROOT guard $car ${NO_FLOOR[*]} --out $params"
  out="$("${PARAMS_CMD[@]}" --root "$FLEET_ROOT" guard "$car" "${NO_FLOOR[@]}" --out "$params" 2>&1)" \
    || { say "REFUSED: the guard params of $car were not written: $out"; verdict_fail; }
  [ -s "$params" ] || { say "REFUSED: the params resolver wrote no $params (it said: $out)"; verdict_fail; }
  look="$(source "$HERE/ros_env.sh" "$car" 2>/dev/null && probe look "${DOMAIN[$car]}" "$LOOK_S")" \
    || { say "cannot look at ROS domain ${DOMAIN[$car]} ($car): ${look:-no answer}"; verdict_fail; }
  read -r guards seen <<<"$look"
  say "domain ${DOMAIN[$car]} ($car): $guards nodes named hive_cmd_guard among $seen nodes seen"
  if [ "$guards" != 0 ]; then
    say "REFUSED: a guard already runs in ROS domain ${DOMAIN[$car]} ($car), not started by this script"
    verdict_fail
  fi
done

# --- 5. start, then wait for each guard's state document ---------------------------------------------------------
for car in "${CARS[@]}"; do
  log="$RUN_DIR/$car.guard.log"
  (
    # shellcheck source=scripts/ros_env.sh
    source "$HERE/ros_env.sh" "$car" || exit 1
    export PYTHONPATH="$ROOT/hive_car_stack${PYTHONPATH:+:$PYTHONPATH}"
    exec setsid "$PY" -m hive_car_stack.cmd_guard --params "$RUN_DIR/$car.guard.json"
  ) >"$log" 2>&1 &
  STARTED="$STARTED $!:$car"
  say "started the guard of $car: process group $!, domain ${DOMAIN[$car]} (log: $log)"
done
declare -A FLOOR
for entry in $STARTED; do
  pid="${entry%%:*}"
  car="${entry##*:}"
  answer="$(source "$HERE/ros_env.sh" "$car" 2>/dev/null && probe state "${DOMAIN[$car]}" "$pid" "$READY_TIMEOUT_S")"
  if [ $? -ne 0 ] || ! kill -0 "$pid" 2>/dev/null; then
    say "the guard of $car is not up: $(tail -1 <<<"$answer")"
    say "last lines of $RUN_DIR/$car.guard.log:"
    tail -12 "$RUN_DIR/$car.guard.log"
    verdict_fail
  fi
  say "$car: first /hive/guard_state: $(head -1 <<<"$answer")"
  FLOOR[$car]="$(tail -1 <<<"$answer")"
done

# --- 6. record and report ----------------------------------------------------------------------------------------
{
  echo "# written by scripts/car_stack_up.sh, read by scripts/car_stack_down.sh"
  echo "CAR_STACK_RUN_DIR=\"$RUN_DIR\""
  echo "CAR_STACK_GROUPS=\"${STARTED# }\""
} >"$CURRENT"
UP=1
printf '%-14s %-7s %-8s %s\n' "car" "domain" "pid" "floor"
for entry in $STARTED; do
  car="${entry##*:}"
  printf '%-14s %-7s %-8s %s\n' "$car" "${DOMAIN[$car]}" "${entry%%:*}" "${FLOOR[$car]}"
done
say "process groups: ${STARTED# }   logs: $RUN_DIR   stop: scripts/car_stack_down.sh"
echo "CAR STACK: UP"
