#!/usr/bin/env bash
# Phase A0E self-check, laptop part: the emulated cars (not hardware), items a to e of the phase gate.
#
#   scripts/a0e_selfcheck.sh
#
# Every gate is first shown REJECTING a deliberately bad case, then run on the real thing:
#   a. spike: three contexts in ONE domain must fail, the fleet's domains pass; then, with the emulator
#      up, each car's own topics are visible in its own ROS domain and in no other;
#   b. per car through its rosbridge: topics with types, scan rate, one camera frame saved; the probe
#      must fail with nothing running and with a stale lidar before it may pass;
#   c. quirks with truth traces: one command holds, a small command does not move the car, a link drop
#      leaves the car driving; the demonstrations must fail with no emulator before they may pass;
#   d. gripper: closed jaws carry the block, open jaws leave it;
#   e. nothing under hive_agent/ names the emulator, and the isolation gate.
# It also writes the interface manifests knowledge/emulated/<robot_id>.json (after showing that an
# emulated capture is refused under knowledge/observed/).
#
# It starts the emulators itself (they must be down) and always stops them. Raw output goes to the
# terminal and to runs/selfcheck/a0e/<timestamp>/selfcheck.log. Emulator truth is read here because
# this is a test script; agents never see it.
# Last line: A0E SELF-CHECK: PASS or A0E SELF-CHECK: FAIL (<items>). Exit status: 0 pass, 1 fail.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT" || exit 1
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/runs/selfcheck/a0e/$(date +%Y%m%dT%H%M%S)"
mkdir -p "$OUT"
exec > >(tee "$OUT/selfcheck.log") 2>&1

FAILED=""
say() { echo "[selfcheck] $*"; }
item() { echo; echo "================ $* ================"; }
bad() { FAILED="$FAILED $1"; say "ITEM $1: FAIL - $2"; }

# must_fail <item> <what> <command...>: a deliberately bad case; passing is the failure.
must_fail() {
  local id="$1" what="$2" status
  shift 2
  echo "\$ $*      # deliberately bad case ($what): must be rejected"
  "$@"
  status=$?
  if [ "$status" -eq 0 ]; then bad "$id" "the bad case ($what) was ACCEPTED"; else say "rejected as it must be (exit $status): $what"; fi
}
# must_pass <item> <what> <command...>
must_pass() {
  local id="$1" what="$2" status
  shift 2
  echo "\$ $*"
  "$@"
  status=$?
  [ "$status" -eq 0 ] || bad "$id" "$what (exit $status)"
}

EMULATORS_UP=0
stop_emulators() { [ "$EMULATORS_UP" -eq 0 ] || { "$HERE/emulators_down.sh"; EMULATORS_UP=0; }; }
trap stop_emulators EXIT

say "date $(date -Is)  commit $(git rev-parse --short HEAD)  dirty $([ -n "$(git status --porcelain)" ] && echo yes || echo no)"
profile="$("$PY" "$HERE/fleet.py" profile 2>&1)" || { say "fleet profile not resolvable: $profile"; echo "A0E SELF-CHECK: FAIL (profile)"; exit 1; }
say "profile HIVE_FLEET=$profile  RMW=$RMW_IMPLEMENTATION  evidence $OUT"
if [ "$profile" != "laptop" ]; then
  say "this is the LAPTOP part of the self-check; profile $profile has no A0E self-check (Phase D0 diffs the manifests)"
  echo "A0E SELF-CHECK: FAIL (profile)"; exit 1
fi
if [ -f "$ROOT/runs/emulators/current.env" ] || pgrep -f 'hive_car_emulator\.world' >/dev/null; then
  say "the emulators are already up: stop them first (scripts/emulators_down.sh)"
  echo "A0E SELF-CHECK: FAIL (emulators already up)"; exit 1
fi

# The cars, from the emulator config: "car <id> <domain> <port> <cmd topic> <own topics,comma>"; plus the
# control and Hive domains. A car's own topics are the ones no other car serves.
mapfile -t ROWS < <("$PY" - "$ROOT" <<'EOF'
import sys

sys.path.insert(0, sys.argv[1] + "/scripts")
import emulator_config
import fleet

config = emulator_config.build(sys.argv[1])
served = {}
for car in config["cars"]:
    value = lambda key: car["facts"].get(key, {}).get("value")
    topics = [value("drive.cmd_topic")] + list(value("drive.debug_topics") or [])
    served[car["id"]] = topics + [value(f"{g}.topic") for g in ("lidar", "camera", "gripper") if value(f"{g}.topic")]
for car in config["cars"]:
    others = {t for other, topics in served.items() if other != car["id"] for t in topics}
    own = [t for t in served[car["id"]] if t not in others]
    print("car", car["id"], car["domain_id"], car["rosbridge_port"], served[car["id"]][0], ",".join(own))
print("control", config["control_domain_id"])
print("hive", fleet.load_fleet(sys.argv[1] + "/fleet.laptop.yaml")["hive_domain_id"])
EOF
)
CARS=(); CONTROL=""; HIVE=""
for row in "${ROWS[@]}"; do
  case "$row" in
    car\ *) CARS+=("${row#car }") ;;
    control\ *) CONTROL="${row#control }" ;;
    hive\ *) HIVE="${row#hive }" ;;
  esac
done
[ "${#CARS[@]}" -ge 1 ] && [ -n "$CONTROL" ] && [ -n "$HIVE" ] || { say "cannot read the cars from the emulator config"; echo "A0E SELF-CHECK: FAIL (config)"; exit 1; }
read -r FIRST_CAR FIRST_DOMAIN _ <<<"${CARS[0]}"
read -r SECOND_CAR _ <<<"${CARS[1]:-${CARS[0]}}"

# ---------------------------------------------------------------------------------------------------
item "a.1 spike: one context per ROS domain (emulators down)"
must_fail a "all three contexts in ROS domain $FIRST_DOMAIN" "$HERE/spike_domains_check.sh" "$FIRST_DOMAIN" "$FIRST_DOMAIN" "$FIRST_DOMAIN"
must_pass a "the spike on the fleet's domains" "$HERE/spike_domains_check.sh"

item "falsification with nothing running: the probe and the quirk demonstrations must fail"
must_fail b "no rosbridge is running" "$PY" "$HERE/rosbridge_probe.py" --seconds 2 --frame-dir "$OUT/frames_nothing_up"
must_fail c "no emulator is running" "$PY" "$HERE/a0e_quirks.py" hold
must_fail up "profile desktop without --regression-on-desktop" env HIVE_FLEET=desktop "$HERE/emulators_up.sh"

# ---------------------------------------------------------------------------------------------------
item "emulators up"
echo "\$ scripts/emulators_up.sh"
if ! "$HERE/emulators_up.sh"; then
  bad up "the emulators did not come up"
  echo "A0E SELF-CHECK: FAIL ($FAILED )"; exit 1
fi
EMULATORS_UP=1
must_fail up "the emulators are already up" "$HERE/emulators_up.sh"
must_pass up "the control channel answers" "$PY" "$HERE/emu_ctl.py" ping

# ---------------------------------------------------------------------------------------------------
item "a.2 each emulated car's own topics are visible only in its own ROS domain"
declare -A GRAPH
DOMAINS=()
for row in "${CARS[@]}"; do read -r _ domain _ <<<"$row"; DOMAINS+=("$domain"); done
for domain in "${DOMAINS[@]}" "$CONTROL" "$HIVE"; do
  echo "\$ python scripts/graph_probe.py $domain --wait 3"
  GRAPH[$domain]="$("$PY" "$HERE/graph_probe.py" "$domain" --wait 3 2>&1)" || bad a "graph_probe could not query domain $domain"
  echo "${GRAPH[$domain]}"
done
for row in "${CARS[@]}"; do
  read -r car domain _ cmd own <<<"$row"
  grep -qE "^$cmd .* subs=[1-9]" <<<"${GRAPH[$domain]}" || bad a "$car: no subscriber on $cmd in its domain $domain"
  for topic in ${own//,/ }; do
    grep -q "^$topic " <<<"${GRAPH[$domain]}" || bad a "$car: $topic is not visible in its own domain $domain"
    for other in "${DOMAINS[@]}" "$CONTROL" "$HIVE"; do
      [ "$other" = "$domain" ] && continue
      if grep -q "^$topic " <<<"${GRAPH[$other]}"; then bad a "$car: $topic is visible in domain $other"; fi
    done
    say "$car: $topic visible in domain $domain only (positive control: the same command lists it there)"
  done
done
grep -q "^/emu/request " <<<"${GRAPH[$CONTROL]}" || bad a "the control channel is not visible in the control domain $CONTROL"
for domain in "${DOMAINS[@]}" "$HIVE"; do
  if grep -q "^/emu/" <<<"${GRAPH[$domain]}"; then bad a "the control channel is visible in domain $domain"; fi
done
say "control channel /emu/* visible in domain $CONTROL only"

# ---------------------------------------------------------------------------------------------------
item "b. per car through its rosbridge: topics with types, scan rate, one camera frame"
must_pass b "starting the scan_stale fault" "$PY" "$HERE/emu_ctl.py" fault scan_stale --duration 120
must_fail b "the emulated lidar is stale" "$PY" "$HERE/rosbridge_probe.py" --seconds 3 --frame-dir "$OUT/frames_stale"
must_pass b "clearing the fault" "$PY" "$HERE/emu_ctl.py" clear-faults
must_pass b "the rosbridge probe" "$PY" "$HERE/rosbridge_probe.py" --seconds 5 --frame-dir "$OUT/frames"
echo "\$ ls -l $OUT/frames"
ls -l "$OUT/frames" || bad b "no frame was saved"
ls "$OUT/frames"/*.png >/dev/null 2>&1 || bad b "no camera frame PNG in $OUT/frames"

# ---------------------------------------------------------------------------------------------------
item "c. quirks, with truth traces (emulated cars; truth is for this test script only)"
must_pass c "the hold, deadband and link_drop demonstrations" "$PY" "$HERE/a0e_quirks.py" hold deadband link_drop

item "d. gripper: closed jaws carry the block, open jaws leave it"
must_pass d "the gripper demonstration" "$PY" "$HERE/a0e_quirks.py" gripper
must_pass d "resetting the world" "$PY" "$HERE/emu_ctl.py" reset

# ---------------------------------------------------------------------------------------------------
item "interface manifests: knowledge/emulated/<robot_id>.json"
must_fail manifest "an emulated capture filed under knowledge/observed/" \
  "$PY" "$HERE/interface_manifest.py" capture "$FIRST_CAR" --out "$ROOT/knowledge/observed/$FIRST_CAR.json"
[ ! -e "$ROOT/knowledge/observed/$FIRST_CAR.json" ] || bad manifest "the refused capture was written anyway"
for row in "${CARS[@]}"; do
  read -r car _ <<<"$row"
  must_pass manifest "capturing $car" "$PY" "$HERE/interface_manifest.py" capture "$car"
  must_pass manifest "capturing $car a second time" "$PY" "$HERE/interface_manifest.py" capture "$car" --out "$OUT/manifest_again_$car.json"
  must_pass manifest "two captures of $car are the same interface" \
    "$PY" "$HERE/interface_manifest.py" diff "$ROOT/knowledge/emulated/$car.json" "$OUT/manifest_again_$car.json"
done
if [ "$FIRST_CAR" != "$SECOND_CAR" ]; then
  must_fail manifest "two different cars compared" \
    "$PY" "$HERE/interface_manifest.py" diff "$ROOT/knowledge/emulated/$FIRST_CAR.json" "$ROOT/knowledge/emulated/$SECOND_CAR.json"
fi

# ---------------------------------------------------------------------------------------------------
item "e. agents cannot reach the emulator"
echo "\$ git grep -n hive_car_emulator -- hive_agent/      # nothing between the markers = empty"
echo "--- begin"
git grep -n hive_car_emulator -- hive_agent/
grep_status=$?
echo "--- end (git grep exit $grep_status; 1 = no match)"
[ "$grep_status" -eq 1 ] || bad e "git grep found hive_car_emulator under hive_agent/ (or failed): exit $grep_status"
must_pass e "the isolation gate" "$HERE/check_isolation.sh"

# ---------------------------------------------------------------------------------------------------
item "emulators down"
echo "\$ scripts/emulators_down.sh"
"$HERE/emulators_down.sh" || bad down "the emulators did not stop"
EMULATORS_UP=0

echo
if [ -z "$FAILED" ]; then
  echo "A0E SELF-CHECK: PASS (emulated cars, profile laptop; evidence in $OUT)"
  exit 0
fi
echo "A0E SELF-CHECK: FAIL (items:$FAILED )"
exit 1
