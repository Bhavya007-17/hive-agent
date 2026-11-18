#!/usr/bin/env bash
# Phase A1 self-check, laptop part: the emulated cars (not hardware), items a to g of the phase gate.
#
#   scripts/a1_selfcheck.sh
#
# Every item is first shown REJECTING a deliberately bad case (a rejection counts only with its own marker in the
# output), then run on the real thing:
#   a. guard unit tests: each core mutant (cap clamp, deadman, estop latch, override, precedence) must fail its tests
#      and the real core pass them (a mutant that changes nothing must be found surviving first), then
#      scripts/guard_floor_falsify.sh (first with an anchor that is not in the core) and every guard test;
#   b. per emulated car through the Python client: capabilities, one read of each sensor topic, a camera frame as
#      PNG, gripper open then close with the jaws in truth;
#   c. the lidar car: timed_move v 0.15 for 0.5 s through the capability; the floor: v 0.05 on a guard without a
#      floor first (the car does not move: rejected), then with the floor (lifted, moved, stopped);
#   d. SIGKILL of the MCP server while a direct command refreshes: the guard's zero within 0.5 s;
#   e. the manual_publisher fault on the lidar car: override, nothing published, back to idle;
#   f. measure_deadband.py on each car (guards up --no-floor; it must refuse a guard with a floor first), the
#      deadband block of each robots/<id>.emulated.yaml printed, body.py lint, the motor model's prediction;
#   g. gen_agenticros_config.py --check (it must fail on a temp root with a hand-edited config first).
# b to e also run their judges on hand-made bad traces (scripts/a1_checks.py bad <case>) before anything is up.
# Order: what needs nothing running (a, g, the hand-made cases, a check with nothing up); emulators up (a nested
# self-check must refuse); f's bad case (the lidar car's guard with a stand-in floor); car stack up --no-floor (a
# nested self-check must refuse again); f, the world reset, the --no-floor half of c; car stack down; car stack up
# with the floor; b, c, d, e; everything down; the isolation gate.
#
# It starts the emulators and the car stacks itself and stops what it started on every way out. While the emulators
# or a car stack are up it refuses to start, and then starts nothing and leaves no evidence directory.
# Raw output goes to the terminal and to runs/selfcheck/a1/<timestamp>/selfcheck.log. Emulator truth is read by
# scripts/a1_checks.py and scripts/measure_deadband.py, test scripts; agents never see it. Item f rewrites the
# deadband block of robots/<id>.emulated.yaml (the same text when the floors do not change, but for the date).
# The cars and their roles come from scripts/a1_checks.py roles (the fleet and the body facts).
# Last line: A1 SELF-CHECK: PASS (...) or A1 SELF-CHECK: FAIL (items: ...). Exit status: 0 pass, 1 fail.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT" || exit 1
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
# node for the AgenticROS MCP servers (nvm, as scripts/pins.sh builds them)
# shellcheck disable=SC1091
[ -s "$HOME/.nvm/nvm.sh" ] && source "$HOME/.nvm/nvm.sh" >/dev/null
PY="$ROOT/.venv/bin/python"
CHECKS="$HERE/a1_checks.py"
STEP_TIMEOUT_S=400

# The refusals come before the evidence directory and the trap: a run that refuses starts and stops nothing and
# leaves no evidence directory behind. The run itself shows them refusing, nested, once the emulators are up and
# again once a car stack is up too.
refuse() { echo "[selfcheck] $1"; echo "A1 SELF-CHECK: FAIL ($2)"; exit 1; }
if ! profile="$("$PY" "$HERE/fleet.py" profile 2>&1)"; then
  refuse "fleet profile not resolvable: $profile" profile
fi
[ "$profile" = "laptop" ] ||
  refuse "this is the LAPTOP part of the A1 self-check (emulated cars); profile $profile has none" profile
UP=""
if [ -f "$ROOT/runs/emulators/current.env" ] || pgrep -f 'hive_car_emulator\.world' >/dev/null; then
  echo "[selfcheck] the emulators are already up: stop them first (scripts/emulators_down.sh)"
  UP="$UP emulators"
fi
if [ -f "$ROOT/runs/car_stack/current.env" ] || pgrep -f 'hive_car_stack\.cmd_guard' >/dev/null; then
  echo "[selfcheck] a car stack is already up: stop it first (scripts/car_stack_down.sh)"
  UP="$UP car_stack"
fi
[ -z "$UP" ] || refuse "nothing may be up when the self-check starts: it starts and stops what it needs" \
  "already up:$UP"

OUT="$ROOT/runs/selfcheck/a1/$(date +%Y%m%dT%H%M%S)"
mkdir -p "$OUT"
exec > >(tee "$OUT/selfcheck.log") 2>&1

FAILED=""
CASE=0
say() { echo "[selfcheck] $*"; }
item() { echo; echo "================ $* ================"; }
bad() { FAILED="$FAILED $1"; say "ITEM $1: FAIL - $2"; }

# must_reject <item> <what> <marker ERE> <command...>: a deliberately bad case. It must fail AND print the marker:
# a failure for another reason (a crash, a timeout) is not the rejection it must be.
must_reject() {
  local id="$1" what="$2" marker="$3" status log
  shift 3
  CASE=$((CASE + 1))
  log="$OUT/bad_case_$CASE.log"
  echo "\$ $*      # deliberately bad case ($what): must be rejected with /$marker/"
  timeout -k 10 "$STEP_TIMEOUT_S" "$@" 2>&1 | tee "$log"
  status=${PIPESTATUS[0]}
  if [ "$status" -eq 0 ]; then
    bad "$id" "the bad case ($what) was ACCEPTED"
  elif ! grep -qE -- "$marker" "$log"; then
    bad "$id" "the bad case ($what) failed (exit $status) without /$marker/: not the rejection it must be"
  else
    say "rejected as it must be (exit $status): $what"
  fi
}
# must_pass <item> <what> <command...>
must_pass() {
  local id="$1" what="$2" status
  shift 2
  echo "\$ $*"
  timeout -k 10 "$STEP_TIMEOUT_S" "$@"
  status=$?
  [ "$status" -eq 0 ] || bad "$id" "$what (exit $status)"
}
# note <what> <command...>: shown for the record, never judged
note() {
  local what="$1" status
  shift
  echo "\$ $*      # $what (for the record, not judged)"
  timeout -k 10 "$STEP_TIMEOUT_S" "$@"
  status=$?
  say "($what: exit $status)"
}

EMULATORS_UP=0
STACK_UP=0
stack_down() {
  [ "$STACK_UP" -eq 1 ] || return 0
  echo "\$ scripts/car_stack_down.sh"
  timeout -k 10 120 "$HERE/car_stack_down.sh" || bad down "the car stack did not stop"
  STACK_UP=0
}
stack_up() {  # stack_up [car_stack_up.sh arguments...]; HIVE_CAR_PARAMS_CMD passes through when set
  echo "\$ ${HIVE_CAR_PARAMS_CMD:+HIVE_CAR_PARAMS_CMD='$HIVE_CAR_PARAMS_CMD' }scripts/car_stack_up.sh $*"
  timeout -k 10 120 "$HERE/car_stack_up.sh" "$@"
  local status=$?
  [ -f "$ROOT/runs/car_stack/current.env" ] && STACK_UP=1
  return "$status"
}
stop_all() {
  stack_down
  if [ "$EMULATORS_UP" -eq 1 ]; then
    echo "\$ scripts/emulators_down.sh"
    timeout -k 10 120 "$HERE/emulators_down.sh" || bad down "the emulators did not stop"
    EMULATORS_UP=0
  fi
}
finish() {
  echo
  if [ -z "$FAILED" ]; then
    echo "A1 SELF-CHECK: PASS (items a-g on the emulated cars, profile laptop; evidence in $OUT)"
    exit 0
  fi
  echo "A1 SELF-CHECK: FAIL (items:$FAILED )"
  exit 1
}
trap stop_all EXIT
trap 'say "interrupted"; exit 1' INT TERM

dirty=no
[ -n "$(git status --porcelain)" ] && dirty=yes
say "date $(date -Is)  commit $(git rev-parse --short HEAD)  dirty $dirty"
say "profile HIVE_FLEET=$profile  RMW=$RMW_IMPLEMENTATION  node $(command -v node || echo MISSING)  evidence $OUT"
say "nothing is up: no runs/emulators/current.env, no runs/car_stack/current.env, no emulator or guard process"

echo "\$ python scripts/a1_checks.py roles"
mapfile -t ROLES < <("$PY" "$CHECKS" roles 2>&1)
printf '%s\n' "${ROLES[@]}"
CARS=()
LIDAR=""
for row in "${ROLES[@]}"; do
  case "$row" in
    car\ *) read -r _ car _ <<<"$row"; CARS+=("$car") ;;
    role\ lidar\ *) LIDAR="${row#role lidar }" ;;
  esac
done
if [ "${#CARS[@]}" -eq 0 ] || [ -z "$LIDAR" ] || [ "$LIDAR" = "-" ]; then
  say "cannot read the cars and the lidar car from scripts/a1_checks.py roles"
  echo "A1 SELF-CHECK: FAIL (roles)"; exit 1
fi
case_item() {
  case "$1" in
    capabilities_*|read_*|snapshot_*|jaws_*) echo b ;;
    timed_*|floor_*) echo c ;;
    kill_*) echo d ;;
    override_*) echo e ;;
    *) echo judges ;;
  esac
}

# ---------------------------------------------------------------------------------------------------------------
item "a. guard unit tests: each core mutant must fail its tests, the real core must pass them"
must_reject a "a mutant that changes nothing" "CHECK core_falsify: REJECTED - mutant noop survived" \
  "$PY" "$CHECKS" core-falsify --noop
must_pass a "the five core mutants" "$PY" "$CHECKS" core-falsify
must_reject a "the floor gate with an anchor that is not in the core" "FLOOR FALSIFICATION: FAIL" \
  env HIVE_FLOOR_ANCHOR=no_such_function "$HERE/guard_floor_falsify.sh"
must_pass a "the floor falsification gate" "$HERE/guard_floor_falsify.sh"
must_pass a "every guard unit test" "$PY" -m pytest hive_car_stack/test -q -p no:cacheprovider

item "g. config regeneration: --check must fail on a hand-edited config, then pass on the repo"
must_pass g "a temp root with one hand-edited config" "$PY" "$CHECKS" config-root "$OUT/g"
must_reject g "--check on the temp root with the hand-edited config" "FAIL  differs: agenticros/configs/laptop/" \
  "$PY" "$HERE/gen_agenticros_config.py" --check --profile laptop --root "$OUT/g/root"
must_pass g "--check on the repo's configs" "$PY" "$HERE/gen_agenticros_config.py" --check --profile laptop

item "b to e, judges first: every judge must reject its hand-made bad trace"
mapfile -t CASES < <("$PY" "$CHECKS" bad --list)
[ "${#CASES[@]}" -ge 1 ] || bad judges "scripts/a1_checks.py bad --list gave no case"
for case in "${CASES[@]}"; do
  must_reject "$(case_item "$case")" "hand-made $case" "CHECK [a-z_]+ [a-z0-9_]+: REJECTED - " \
    "$PY" "$CHECKS" bad "$case"
done

item "with nothing running, a check must not pass"
must_reject c "no emulator and no car stack are running" "CHECK timed [a-z0-9_]+: ERROR - " "$PY" "$CHECKS" timed

# ---------------------------------------------------------------------------------------------------------------
item "emulators up"
echo "\$ scripts/emulators_up.sh"
if ! timeout -k 10 180 "$HERE/emulators_up.sh"; then
  bad up "the emulators did not come up"
  [ -f "$ROOT/runs/emulators/current.env" ] && EMULATORS_UP=1
  finish
fi
EMULATORS_UP=1
must_pass up "the control channel answers" "$PY" "$HERE/emu_ctl.py" ping
must_reject up "a second self-check while the emulators are up" "A1 SELF-CHECK: FAIL \(already up: emulators\)" \
  "$HERE/a1_selfcheck.sh"

item "f, bad case first: measure_deadband.py must refuse a cmd guard with a floor"
FLOOR_CMD="$PY $CHECKS floor-params 0.1"
if HIVE_CAR_PARAMS_CMD="$FLOOR_CMD" stack_up --robot "$LIDAR"; then
  must_reject f "measure_deadband.py against the guard with the stand-in floor 0.1" \
    "DEADBAND $LIDAR: REFUSED - the cmd guard runs with a floor" "$PY" "$HERE/measure_deadband.py" "$LIDAR" --dry-run
else
  bad f "the lidar car's guard with the stand-in floor did not come up"
fi
stack_down

item "car stack up --no-floor (item f and the --no-floor half of c)"
if ! stack_up --no-floor; then
  bad up "the car stack did not come up --no-floor"
  finish
fi
must_reject up "a second self-check while the emulators and a car stack are up" \
  "A1 SELF-CHECK: FAIL \(already up: emulators car_stack\)" "$HERE/a1_selfcheck.sh"

item "f. the emulated floors: measure_deadband.py on each car"
note "the motor model's prediction, before the sweeps" "$PY" "$CHECKS" expected
for car in "${CARS[@]}"; do
  must_pass f "commissioning $car" "$PY" "$HERE/measure_deadband.py" "$car"
  echo "\$ sed -n '/deadband commissioning: written/,/end deadband commissioning/p' robots/$car.emulated.yaml"
  sed -n '/deadband commissioning: written/,/end deadband commissioning/p' "$ROOT/robots/$car.emulated.yaml"
done
must_pass f "body.py lint" "$PY" "$HERE/body.py" lint
must_pass f "the commissioned floors equal the motor model's prediction" "$PY" "$CHECKS" expected
must_pass f "the world reset after the sweeps (start poses, motors off, no faults)" "$PY" "$HERE/emu_ctl.py" reset

item "c, the floor, bad case first: v 0.05 on a guard without a floor (the car does not move)"
must_reject c "timed_move v 0.05 on the lidar car's guard without a floor" \
  "CHECK floor_lift $LIDAR: REJECTED - the car did not move" "$PY" "$CHECKS" floor-lift
stack_down

item "car stack up with the floor (the commissioned wheel_start_mps)"
if ! stack_up; then
  bad up "the car stack did not come up with the floor"
  finish
fi

# ---------------------------------------------------------------------------------------------------------------
item "b. per emulated car, through the Python client"
must_pass b "capabilities, sensor reads, the camera frame and the jaws" "$PY" "$CHECKS" cars --evidence "$OUT/b"
echo "\$ ls -l $OUT/b"
ls -l "$OUT/b" || bad b "no evidence directory"

item "c. the lidar car with the floor: the plan's command, then the floor's"
must_pass c "timed_move v 0.15 for 0.5 s through the capability" "$PY" "$CHECKS" timed
must_pass c "timed_move v 0.05, lifted by the floor" "$PY" "$CHECKS" floor-lift

item "d. SIGKILL of the MCP server while a direct command refreshes"
must_pass d "the guard's zero within 0.5 s of the kill" "$PY" "$CHECKS" kill

item "e. a manual publisher on the lidar car"
must_pass e "override, nothing published, back to idle" "$PY" "$CHECKS" override
must_pass e "the world reset" "$PY" "$HERE/emu_ctl.py" reset

# ---------------------------------------------------------------------------------------------------------------
item "everything down"
stop_all
echo "\$ pgrep -af 'hive_car_emulator|rosbridge|hive_car_stack|synapse-claude-code'      # nothing between the markers"
echo "--- begin"
left="$(pgrep -af 'hive_car_emulator|rosbridge|hive_car_stack|synapse-claude-code')"
[ -n "$left" ] && echo "$left"
echo "--- end"
[ -z "$left" ] || bad down "processes are left after everything was stopped"

item "isolation: nothing under hive_agent/ or hive_car_stack/ reaches the emulator, no car id literal"
must_pass isolation "the isolation gate" "$HERE/check_isolation.sh"

finish
