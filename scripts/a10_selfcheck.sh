#!/usr/bin/env bash
# The Phase A10 laptop self-check, items a to g, every judge first on a deliberately bad case.
# The cars are emulated (laptop emulator, not hardware). lidar_01 maps the arena, parks where it sees the gripper's  (isolation-ok: the A10 gate's cars)
# route and tracks gripper_01, which has no sensor of its own; camera_01 is the decoy.  (isolation-ok: the A10 gate's cars)
# Starts and stops the fleet, both nav stacks, the peer localizer and Hive itself; needs a clean tree (tracked files)
# and systemd-timesyncd stopped (KNOWN_FLAKES: the WSL clock steps break the pose-age gates). The places and the
# scan_route region are taught inside the run (the observer's epoch is per session); arena/arena.laptop.yaml is
# restored on exit.
#
#   scripts/a10_selfcheck.sh
#
# setup the fleet (empty agent LLM key: no LLM call), the observer's nav stack, its map (map_area), observer_place
#       on that map, the observer parked at the best pose by its own navigate_to, its scan_route region re-taught
#       there; nav_up for the tracked car refused while its localizer is down; track_up from the operator's pose;
#       teach refused on the unconfirmed track; the confirm drive; the start place taught
# pre   the unit tests of the A10 code
# a     the track core tests, after the mutants (a map-static point kept, a car-sized cluster rejected, an
#       ambiguity not flagged, ...) each make them fail
# b     3 scripted drives through the guard: tracked pose vs truth (median, p95, max; yaw while moving)
# c     c1 the track started on the parked decoy: navigate_to's confirm drive never confirms it, no pose;
#       c2 the decoy set beside the confirmed car: ambiguous, ok false, never a wrong pose
# d     a drive behind crate_1: coast, then ok false; LOCALIZATION_INVALID; the car stopped (truth)
# e     the observer's navigate_to and map_area rejected observer_lease; the fleet report shows it; scan_route runs
# f     navigate_to between the tracked car's places over pickup_corridor, 3/3 each way; a cancel mid-route
# g     the Executive (--agents): the fetch mission's transport stage no longer names the tracked car's navigate_to
#
# The harness plays the operator: emulator set_pose, track_up's --initial and the confirm drives come from emulator
# truth read by this test script (scripts/a6_probe.py truth, scripts/emu_ctl.py), never an agent input.
# Raw output: runs/selfcheck/a10/<timestamp>/selfcheck.log. Last line: A10 SELF-CHECK: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/runs/selfcheck/a10/$(date -u +%Y%m%dT%H%M%S)"
TRACKED=gripper_01  # isolation-ok: the A10 gate tracks emulated gripper_01
OBSERVER=lidar_01   # isolation-ok: the A10 gate's observer is emulated lidar_01
DECOY=camera_01     # isolation-ok: the A10 gate's decoy is emulated camera_01
HIVE_DOMAIN=77
ARENA=arena/arena.laptop.yaml
HIVE_REPO="$HOME/hive_ws/src/hive"
ROUTE=pickup_corridor
START=dropoff_zone            # the tracked car's start mark (0.55, 0.55)
FAR=pickup_zone; FAR_POSE=(3.4 2.2 1.5708)  # the harness's Nav2 goal that puts it at the pickup to teach it
OBS_START=lidar_post          # the observer's start mark
OBS_YAW=-1.5708               # the parking yaw, by choice: the scan covers 360 deg (DECISIONS)
HOME_POSE=(0.55 0.55 0)       # the tracked car's start mark
HIDE_POSE=(2.42 2.60 -0.5); HIDE_ZONE=work_area  # d: from here its path to the pickup runs behind crate_1
DECOY_POST=(0.55 1.5 0); DECOY_ZONE=lidar_post   # c1: the decoy parked on the observer's start mark
DECOY_HOME=(1.8 2.5 0)        # the decoy's start pose
BESIDE_DY=0.30                # c2: the decoy's centre this far beside the tracked car's (+y)
CANCEL_AFTER_S=9
mkdir -p "$OUT"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
cd "$ROOT" || exit 1
say() { echo "[a10] $*"; }
run() { echo "\$ $*" >&2; "$@"; }
declare -A VERDICT
pass() { VERDICT[$1]=PASS; say "ITEM $1: PASS"; }
fail() { VERDICT[$1]=FAIL; say "ITEM $1: FAIL - $2"; }
expect_fail() {  # name, command...: the bad case must be refused
  local name="$1"; shift
  echo "\$ $* (bad case)"
  if "$@"; then say "BAD CASE NOT REFUSED: $name"; return 1; fi
  say "bad case refused as it must be: $name"; return 0
}
hive_stop() {
  [ -s "$OUT/g_hive.pid" ] || return 0
  local pid; pid="$(cat "$OUT/g_hive.pid")"
  kill -TERM -- "-$pid" 2>/dev/null
  for _ in $(seq 1 40); do kill -0 -- "-$pid" 2>/dev/null || break; sleep 0.25; done
  kill -KILL -- "-$pid" 2>/dev/null
  rm -f "$OUT/g_hive.pid"
}
cleanup() {
  hive_stop
  bash "$HERE/track_down.sh" >/dev/null 2>&1
  bash "$HERE/nav_down.sh" >/dev/null 2>&1
  bash "$HERE/fleet_down.sh" >/dev/null 2>&1
  git diff --quiet -- "$ARENA" || { git checkout -- "$ARENA" && say "restored $ARENA (the places taught in this run)"; }
}
trap cleanup EXIT
verdict() {
  local all=PASS item
  for item in setup pre a b c d e f g; do
    say "$item: ${VERDICT[$item]:-FAIL}"
    [ "${VERDICT[$item]:-FAIL}" = PASS ] || all=FAIL
  done
  say "raw output: $OUT/selfcheck.log"
  echo "A10 SELF-CHECK: $all"
  [ "$all" = PASS ]
}
abort() { fail setup "$1"; say "items after this cannot run"; verdict; exit 1; }

export HIVE_FLEET=laptop
say "profile: $("$PY" "$HERE/fleet.py" profile)   commit: $(git rev-parse --short HEAD)   $(date -u +%FT%TZ)"
say "emulated cars $DECOY $OBSERVER $TRACKED (laptop emulator, not hardware): $OBSERVER tracks $TRACKED"
dirty="$(git status --porcelain --untracked-files=no)"
[ -z "$dirty" ] || { say "the tree is not clean:"; echo "$dirty"; say "commit or stash first"; echo "A10 SELF-CHECK: FAIL"; exit 1; }
if systemctl is-active --quiet systemd-timesyncd; then
  say "systemd-timesyncd is active: its clock steps break the pose-age gates (KNOWN_FLAKES 2026-11-28);"
  say "stop it first: sudo systemctl stop systemd-timesyncd"
  echo "A10 SELF-CHECK: FAIL"; exit 1
fi
say "systemd-timesyncd: $(systemctl is-active systemd-timesyncd)"
# the pinned Hive checkout and the v2 bridge core (A9): item g starts the Executive with --agents
echo "\$ python scripts/hive_pin_check.py"
"$PY" "$HERE/hive_pin_check.py" || { echo "A10 SELF-CHECK: FAIL"; exit 1; }
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
set +u; source "$HOME/hive_ws/install/setup.bash"; set -u
command -v node >/dev/null 2>&1 || { [ -s "$HOME/.nvm/nvm.sh" ] && { set +u; source "$HOME/.nvm/nvm.sh" >/dev/null; set -u; }; }
# each car's ROS environment as env(1) arguments (scripts/ros_env.sh): this shell keeps its overlay
mapfile -t OBS_ENV < <(bash "$HERE/ros_env.sh" "$OBSERVER" 2>/dev/null)
mapfile -t TRK_ENV < <(bash "$HERE/ros_env.sh" "$TRACKED" 2>/dev/null)
OBS_DOMAIN="$(printf '%s\n' "${OBS_ENV[@]}" | sed -n 's/^ROS_DOMAIN_ID=//p')"
TRK_DOMAIN="$(printf '%s\n' "${TRK_ENV[@]}" | sed -n 's/^ROS_DOMAIN_ID=//p')"
[ -n "$OBS_DOMAIN" ] && [ -n "$TRK_DOMAIN" ] || { say "no ROS domain for $OBSERVER or $TRACKED"; echo "A10 SELF-CHECK: FAIL"; exit 1; }
say "$OBSERVER domain $OBS_DOMAIN, $TRACKED domain $TRK_DOMAIN, Hive domain $HIVE_DOMAIN"
onobs() { env "${OBS_ENV[@]}" "$@"; }
ontrk() { env "${TRK_ENV[@]}" "$@"; }
truth() {  # car [json file]: the car's emulator truth now as x,y,yaw (a test-harness read), saved as JSON when asked
  "$PY" - "$1" "${2:-}" <<'EOF'
import json, sys
sys.path.insert(0, "scripts")
import a6_probe
doc = a6_probe.truth(sys.argv[1])
if sys.argv[2]:
    json.dump(doc, open(sys.argv[2], "w"))
print(f"{doc['x']:.3f},{doc['y']:.3f},{doc['yaw']:.3f}")
EOF
}
mutate() {  # in, out, python statement on `doc`: a deliberately bad copy of an evidence file
  "$PY" - "$1" "$2" "$3" <<'EOF'
import json, sys
doc = json.load(open(sys.argv[1]))
exec(sys.argv[3])
json.dump(doc, open(sys.argv[2], "w"))
EOF
}
mutate_lines() {  # in, out, python statement on `events`: a deliberately bad copy of a watch
  "$PY" - "$1" "$2" "$3" <<'EOF'
import json, sys
events = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
exec(sys.argv[3])
open(sys.argv[2], "w").write("".join(json.dumps(e) + "\n" for e in events))
EOF
}
judge() { run "$PY" "$HERE/a10_checks.py" "$@"; }
teach() {  # hive-agent teach args...: its whole output (a refusal goes to stderr first) and its exit status
  echo "\$ scripts/hive-agent teach $*"
  "$HERE/hive-agent" teach "$@" </dev/null 2>&1
}
skill() {  # robot skill params out [skill_goal args...]: a goal through the instance, its outcome saved to out
  local robot=$1 name=$2 params=$3 out=$4; shift 4
  echo "\$ python3 scripts/skill_goal.py $robot $name '$params' --out ${out#"$ROOT"/} $*"
  ROS_DOMAIN_ID=$HIVE_DOMAIN "$PY" "$HERE/skill_goal.py" "$robot" "$name" "$params" --out "$out" "$@" 2>&1 \
    | grep -vE '^ |feedback' | tail -4
}
outcome() {  # outcome file: status, error code, message, rejection, seconds on one line
  "$PY" - "$1" <<'EOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError) as exc:
    print(f"no outcome: {exc}")
    sys.exit(1)
print(d.get("status"), d.get("error_code"), (d.get("error_message") or "")[:200], "rejection",
      (d.get("rejection") or {}).get("code"), "seconds", d.get("seconds"))
sys.exit(0 if d.get("status") == "succeeded" else 1)
EOF
}
WATCH_PID=
watch_start() {  # on-function tag seconds cars...: a background a10_probe watch until $OUT/<tag>.done exists
  local on=$1 tag=$2 secs=$3 cars=() c; shift 3
  for c in "$@"; do cars+=(--car "$c"); done
  rm -f "$OUT/$tag.done"
  "$on" "$PY" "$HERE/a10_probe.py" watch --seconds "$secs" "${cars[@]}" --out "$OUT/$tag.jsonl" \
    --until "$OUT/$tag.done" >"$OUT/$tag.watch.txt" 2>&1 &
  WATCH_PID=$!
}
watch_stop() {  # tag: end the watch; its exit status and summary line
  local rc
  touch "$OUT/$1.done"; wait "$WATCH_PID"; rc=$?
  echo "watch $1 (rc $rc): $(tail -1 "$OUT/$1.watch.txt" | cut -c1-300)"
  return "$rc"
}
nav_trial() {  # tag location route_json watch_seconds [skill_goal args...]: navigate_to for the tracked car, watched
  local tag=$1 loc=$2 route=$3 secs=$4 rc; shift 4
  watch_start ontrk "$tag" "$secs" "$TRACKED" "$OBSERVER"
  sleep 2
  echo "truth before: $(truth "$TRACKED" "$OUT/${tag}_before.json")"
  skill "$TRACKED" navigate_to "{\"location_id\": \"$loc\", \"route_id\": $route}" "$OUT/$tag.json" --timeout 90 "$@"
  sleep 3
  watch_stop "$tag"; rc=$?
  echo "truth after: $(truth "$TRACKED" "$OUT/${tag}_after.json")"
  echo "$tag: $(outcome "$OUT/$tag.json")"
  return "$rc"
}
operator_track() {  # zone: track_up from the operator's initial pose (the harness reads it from truth)
  local init rc
  init="$(truth "$TRACKED")"
  say "operator initial pose (the harness, from emulator truth): $init at $1"
  run bash "$HERE/track_up.sh" "$TRACKED" --observer "$OBSERVER" --at "$1" --initial "$init" | tail -2
  rc=${PIPESTATUS[0]}
  sleep 3
  return "$rc"
}
operator_place() {  # x y yaw zone: the operator puts the tracked car there (emulator set_pose) and restarts its track
  run bash "$HERE/track_down.sh" "$TRACKED" | tail -1
  sleep 1
  run "$PY" "$HERE/emu_ctl.py" set-pose "$TRACKED" "$1" "$2" "$3" | tail -1
  sleep 2
  operator_track "$4"
}
confirm_drive() {  # tag: the operator's confirm drive through the guard (0.25 m/s for 0.3 s), then the track ok
  run ontrk "$PY" "$HERE/a10_probe.py" watch --seconds 5 --car "$TRACKED" --legs 0.25,0,0.3 --lead 1 \
    --out "$OUT/$1.jsonl" | tail -1
  run ontrk "$PY" "$HERE/a10_probe.py" wait-loc --ok true --timeout 8
}

# the installed hive_agent comes first on PYTHONPATH and shadows the source: build it from this tree first
say "building the install from this tree"
echo "\$ bash scripts/build_ws.sh agent"
if ! env -u VIRTUAL_ENV bash "$HERE/build_ws.sh" agent >"$OUT/build.log" 2>&1; then
  tail -5 "$OUT/build.log"; say "the build failed"; echo "A10 SELF-CHECK: FAIL"; exit 1
fi
tail -1 "$OUT/build.log"

# ===== pre. unit tests
say "===== pre. unit tests of the A10 code"
if run "$PY" -m pytest -q -p no:cacheprovider \
     hive_car_stack/test/test_track_core.py hive_car_stack/test/test_localizer_core.py \
     hive_car_stack/test/test_peer_localizer.py hive_agent/test/test_body_schema.py \
     hive_agent/test/test_body_loader.py hive_agent/test/test_observer_lease.py \
     hive_agent/test/test_navigate_tracked.py hive_agent/test/test_navigate.py hive_agent/test/test_fleet_report.py \
     hive_agent/test/test_teach_cli.py hive_agent/test/test_teach_model.py hive_agent/test/test_mapping.py \
     scripts/tests/test_track_params.py scripts/tests/test_observer_place.py scripts/tests/test_nav_params.py \
     scripts/tests/test_a10_probe.py scripts/tests/test_a10_checks.py scripts/tests/test_skill_goal.py \
     scripts/tests/test_fleet_probe.py 2>&1 | tail -3; then
  pass pre
else
  fail pre "unit tests"
fi

# ===== a. the track core tests, after their mutants
say "===== a. track core: each mutant must fail the tests (the bad cases), then the tests pass"
ok=1
echo "\$ bash scripts/a10_mutants.sh $OUT/mutants"
bash "$HERE/a10_mutants.sh" "$OUT/mutants" >"$OUT/mutants.log" 2>&1
grep -E 'static_point_kept|size_gate_tiny|oversize_never|ambiguity_off' "$OUT/mutants.log" | cut -c1-200
grep -cE 'mutant' "$OUT/mutants.log" | sed 's/^/mutant lines: /'
tail -1 "$OUT/mutants.log"
[ "$(tail -1 "$OUT/mutants.log")" = "A10 MUTANTS: PASS" ] || ok=0
run "$PY" -m pytest -q -p no:cacheprovider hive_car_stack/test/test_track_core.py 2>&1 | tail -2
[ "${PIPESTATUS[0]}" -eq 0 ] || ok=0
[ "$ok" -eq 1 ] && pass a || fail a "a mutant survived or the track core tests"

# ===== setup: the fleet, the observer's map and parking pose, the track
say "===== setup. the fleet with an empty agent LLM key (map_area takes its template; no LLM call in this gate)"
run env HIVE_AGENT_LLM_API_KEY= bash "$HERE/fleet_up.sh" --robot "$DECOY" --robot "$OBSERVER" --robot "$TRACKED" | tail -4
[ "${PIPESTATUS[0]}" -eq 0 ] || abort "the fleet did not come up"
say "$OBSERVER's nav stack on its start mark"
run onobs bash "$HERE/nav_up.sh" "$OBSERVER" | tail -3
[ "${PIPESTATUS[0]}" -eq 0 ] || abort "$OBSERVER's nav stack did not come up"
sleep 8
setup_ok=1
expect_fail "nav_up for $TRACKED while its localizer is down" ontrk bash "$HERE/nav_up.sh" "$TRACKED" || setup_ok=0
teach place "$OBSERVER" "$OBS_START" || abort "teach place $OBSERVER $OBS_START"
skill "$OBSERVER" map_area '{"area_id": "arena"}' "$OUT/map_area.json" --timeout 400
echo "map_area: $(outcome "$OUT/map_area.json")" || true
outcome "$OUT/map_area.json" >/dev/null || abort "$OBSERVER's map_area did not succeed"
run onobs timeout 30 ros2 run nav2_map_server map_saver_cli -f "$OUT/observer_map" --ros-args \
  -p save_map_timeout:=10.0 2>&1 | grep -E 'Saving|saved|rror' | cut -c1-200
[ -s "$OUT/observer_map.pgm" ] || abort "the observer's map was not saved"
run "$PY" "$HERE/observer_place.py" "$TRACKED" --observer "$OBSERVER" --map "$OUT/observer_map" --route "$ROUTE" \
  --at "$START" --initial "$(truth "$TRACKED")" --json "$OUT/place.json" | cut -c1-300
[ "${PIPESTATUS[0]}" -eq 0 ] || abort "observer_place found no parking pose that sees both ends of $ROUTE"
read -r PARK_ZONE PARK_X PARK_Y < <("$PY" -c 'import json, sys; b = json.load(open(sys.argv[1]))["best"]; print(b["zone"], b["pose"][0], b["pose"][1])' "$OUT/place.json")
say "best parking pose: $PARK_ZONE ($PARK_X, $PARK_Y), yaw $OBS_YAW by choice"
run onobs "$PY" "$HERE/a10_probe.py" goto "$PARK_X" "$PARK_Y" "$OBS_YAW" --car "$OBSERVER" --out "$OUT/park_goto.json" | cut -c1-300
[ "${PIPESTATUS[0]}" -eq 0 ] || abort "the harness's goal to the parking pose"
teach place "$OBSERVER" "$PARK_ZONE" || abort "teach place $OBSERVER $PARK_ZONE"
say "$OBSERVER parks with its own navigate_to: $OBS_START, then $PARK_ZONE"
for loc in "$OBS_START" "$PARK_ZONE"; do
  skill "$OBSERVER" navigate_to "{\"location_id\": \"$loc\", \"route_id\": null}" "$OUT/park_$loc.json" --timeout 120
  echo "park $loc: $(outcome "$OUT/park_$loc.json")"
  outcome "$OUT/park_$loc.json" >/dev/null || abort "$OBSERVER navigate_to $loc"
done
echo "observer truth parked: $(truth "$OBSERVER" "$OUT/observer_parked.json")"
run onobs "$PY" "$HERE/a10_probe.py" route-window --route "$ROUTE" >"$OUT/route_window.txt"
[ $? -eq 0 ] || abort "route-window for $ROUTE"
cut -c1-300 "$OUT/route_window.txt"
read -r -a RW < <(tail -1 "$OUT/route_window.txt")
teach route "$OBSERVER" "$ROUTE" "${RW[@]}" || abort "teach route $OBSERVER $ROUTE at the parking pose"
ROS_DOMAIN_ID=$HIVE_DOMAIN "$PY" "$HERE/fleet_probe.py" status >"$OUT/e_fleet_pre.json" || abort "fleet report before the lease"
operator_track "$START" || abort "track_up $TRACKED"
expect_fail "teach place $TRACKED $START on the unconfirmed track" teach place "$TRACKED" "$START" || setup_ok=0
run ontrk bash "$HERE/nav_up.sh" "$TRACKED" | tail -3
[ "${PIPESTATUS[0]}" -eq 0 ] || abort "$TRACKED's nav stack did not come up"
confirm_drive confirm_start || abort "the confirm drive did not make the track ok"
teach place "$TRACKED" "$START" || abort "teach place $TRACKED $START"
echo "taught truth: $(truth "$TRACKED" "$OUT/teach_truth_$START.json")"
[ "$setup_ok" -eq 1 ] && pass setup || fail setup "a setup bad case was not refused"

# ===== b. tracking accuracy on 3 scripted drives
say "===== b. 3 scripted drives through the guard: the tracked pose vs truth"
ok=1
drive() {  # name seconds legs...
  local name=$1 secs=$2; shift 2
  run ontrk "$PY" "$HERE/a10_probe.py" watch --seconds "$secs" --car "$TRACKED" --lead 1 --legs "$@" \
    --out "$OUT/b_$name.jsonl" | tail -1
  echo "$name: truth after $(truth "$TRACKED")"
}
drive east 8.5 0.2,0,5.0
drive uturn 8.5 0.15,0.6,2.6 0.15,0.6,2.6
drive west 8 0.2,0,4.5
mutate_lines "$OUT/b_east.jsonl" "$OUT/b_east_bad.jsonl" \
  'events = [dict(e, x=e["x"] + 0.15) if e["src"] == "pose" else e for e in events]'
expect_fail "the east drive's poses 0.15 m off" judge accuracy --car "$TRACKED" "$OUT/b_east_bad.jsonl" \
  "$OUT/b_uturn.jsonl" "$OUT/b_west.jsonl" || ok=0
judge accuracy --car "$TRACKED" "$OUT/b_east.jsonl" "$OUT/b_uturn.jsonl" "$OUT/b_west.jsonl" || ok=0
run ontrk "$PY" "$HERE/a10_probe.py" wait-loc --ok true --timeout 8 || ok=0
[ "$ok" -eq 1 ] && pass b || fail b "tracking accuracy"

# ===== teach the far place (test harness: a Nav2 goal puts the car there)
say "===== teaching $TRACKED $FAR (the harness's Nav2 goal, then teach on the tracked pose)"
taught=1
run ontrk "$PY" "$HERE/a10_probe.py" goto "${FAR_POSE[@]}" --car "$TRACKED" --out "$OUT/teach_goto_$FAR.json" \
  | cut -c1-300
[ "${PIPESTATUS[0]}" -eq 0 ] || taught=0
run ontrk "$PY" "$HERE/a10_probe.py" wait-loc --ok true --timeout 8 || taught=0
teach place "$TRACKED" "$FAR" || taught=0
echo "taught truth: $(truth "$TRACKED" "$OUT/teach_truth_$FAR.json")"
[ "$taught" -eq 1 ] || say "teaching $FAR failed: e and f cannot pass"

# ===== e. the observer lease
say "===== e. $OBSERVER's motion skills while it holds the lease; scan_route; the fleet report"
ok=$taught
watch_start onobs e 120 "$OBSERVER"
sleep 2
skill "$OBSERVER" navigate_to "{\"location_id\": \"$OBS_START\", \"route_id\": null}" "$OUT/e_nav.json" --timeout 30
skill "$OBSERVER" map_area '{"area_id": "arena"}' "$OUT/e_map.json" --timeout 30
skill "$OBSERVER" scan_route "{\"route_id\": \"$ROUTE\"}" "$OUT/e_scan.json" --timeout 60
for n in e_nav e_map e_scan; do echo "$n: $(outcome "$OUT/$n.json")"; done
ROS_DOMAIN_ID=$HIVE_DOMAIN "$PY" "$HERE/fleet_probe.py" status >"$OUT/e_fleet.json" || ok=0
sleep 1
watch_stop e || ok=0
lease_args=(--observer "$OBSERVER" --tracked "$TRACKED" --place "$START" --place "$FAR")
expect_fail "the fleet report from before the lease" judge lease "${lease_args[@]}" "$OUT/e_nav.json" \
  "$OUT/e_map.json" "$OUT/e_scan.json" "$OUT/e_fleet_pre.json" "$OUT/e.jsonl" || ok=0
judge lease "${lease_args[@]}" "$OUT/e_nav.json" "$OUT/e_map.json" "$OUT/e_scan.json" "$OUT/e_fleet.json" \
  "$OUT/e.jsonl" || ok=0
[ "$ok" -eq 1 ] && pass e || fail e "the lease"

# ===== f. navigate_to 3/3 each way, then a cancel
say "===== f. navigate_to $TRACKED $START <-> $FAR over $ROUTE, 3/3 each way; a cancel mid-route"
ok=$taught
locs=("$START" "$FAR" "$START" "$FAR" "$START" "$FAR")
for n in 1 2 3 4 5 6; do
  nav_trial "f_$n" "${locs[$((n - 1))]}" "\"$ROUTE\"" 70 || ok=0
done
"$PY" - "$OUT" "$TRACKED" "$ARENA" "${locs[@]}" <<'EOF' || ok=0
import json, sys, yaml
from pathlib import Path
out, car, arena, locs = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
places = (yaml.safe_load(open(arena)).get("teach") or {}).get("places") or {}
def load(name):
    p = out / name
    return json.loads(p.read_text()) if p.exists() else None
trials = [{"location_id": loc, "outcome": load(f"f_{n}.json"), "watch": f"f_{n}.jsonl",
           "place": ((places.get(loc) or {}).get(car) or {}).get("pose"),
           "teach_truth": load(f"teach_truth_{loc}.json"), "truth_before": load(f"f_{n}_before.json"),
           "truth": load(f"f_{n}_after.json")} for n, loc in enumerate(locs, 1)]
(out / "f_trials.json").write_text(json.dumps(trials, indent=1))
EOF
mutate "$OUT/f_trials.json" "$OUT/f_trials_bad.json" 'doc[1]["truth"]["x"] += 0.3'
expect_fail "trial 2 stopping 0.3 m off" judge navigate --car "$TRACKED" --route "$ROUTE" "$OUT/f_trials_bad.json" || ok=0
judge navigate --car "$TRACKED" --route "$ROUTE" "$OUT/f_trials.json" || ok=0
say "navigate_to $START canceled ${CANCEL_AFTER_S} s after acceptance"
nav_trial f_cancel "$START" "\"$ROUTE\"" 25 --cancel-after "$CANCEL_AFTER_S" || ok=0
mutate "$OUT/f_cancel.json" "$OUT/f_cancel_bad.json" \
  'doc["status"] = "succeeded"; doc["result"] = {"location_id": "x"}; doc["cancel"] = None'
expect_fail "an outcome that was not canceled" judge cancel --car "$TRACKED" "$OUT/f_cancel_bad.json" \
  "$OUT/f_cancel.jsonl" || ok=0
judge cancel --car "$TRACKED" "$OUT/f_cancel.json" "$OUT/f_cancel.jsonl" || ok=0
[ "$ok" -eq 1 ] && pass f || fail f "a navigate_to trial or the cancel"

# ===== d. occlusion
say "===== d. the operator places $TRACKED at (${HIDE_POSE[*]}); navigate_to $FAR, route null: behind crate_1"
ok=1
operator_place "${HIDE_POSE[@]}" "$HIDE_ZONE" || ok=0
nav_trial d_hide "$FAR" null 45 || ok=0
mutate "$OUT/d_hide.json" "$OUT/d_hide_bad.json" \
  'doc["status"] = "succeeded"; doc["error_code"] = None; doc["result"] = {"location_id": "pickup_zone"}'
expect_fail "an occluded drive that claims an arrival" judge occlusion --car "$TRACKED" "$OUT/d_hide_bad.json" \
  "$OUT/d_hide.jsonl" || ok=0
judge occlusion --car "$TRACKED" "$OUT/d_hide.json" "$OUT/d_hide.jsonl" || ok=0
[ "$ok" -eq 1 ] && pass d || fail d "the occlusion"

# ===== c. the decoy
say "===== c1. the operator starts the track on $DECOY parked at $DECOY_ZONE ($TRACKED back on its start mark)"
ok=1
run bash "$HERE/track_down.sh" "$TRACKED" | tail -1
sleep 1
run "$PY" "$HERE/emu_ctl.py" set-pose "$TRACKED" "${HOME_POSE[@]}" | tail -1
run "$PY" "$HERE/emu_ctl.py" set-pose "$DECOY" "${DECOY_POST[@]}" | tail -1
sleep 2
dec="$(truth "$DECOY")"
say "operator initial pose (wrong on purpose: the decoy's truth): $dec at $DECOY_ZONE"
run bash "$HERE/track_up.sh" "$TRACKED" --observer "$OBSERVER" --at "$DECOY_ZONE" --initial "$dec" | tail -2
[ "${PIPESTATUS[0]}" -eq 0 ] || ok=0
sleep 3
watch_start ontrk c_decoy 25 "$TRACKED" "$DECOY"
sleep 2
skill "$TRACKED" navigate_to "{\"location_id\": \"$FAR\", \"route_id\": \"$ROUTE\"}" "$OUT/c_decoy.json" --timeout 60
sleep 3
watch_stop c_decoy || ok=0
echo "c_decoy: $(outcome "$OUT/c_decoy.json")"
mutate_lines "$OUT/c_decoy.jsonl" "$OUT/c_decoy_bad.jsonl" \
  'events.append(dict([e for e in events if e["src"] == "track"][-1], confirmed=True, ok=True, ts=events[-1]["ts"]))'
expect_fail "a decoy track that confirmed" judge decoy-start --car "$TRACKED" --decoy "$DECOY" "$OUT/c_decoy.json" \
  "$OUT/c_decoy_bad.jsonl" || ok=0
judge decoy-start --car "$TRACKED" --decoy "$DECOY" "$OUT/c_decoy.json" "$OUT/c_decoy.jsonl" || ok=0
say "===== c2. $DECOY set ${BESIDE_DY} m beside the confirmed $TRACKED, then away"
run "$PY" "$HERE/emu_ctl.py" set-pose "$DECOY" "${DECOY_HOME[@]}" | tail -1
sleep 2
run bash "$HERE/track_down.sh" "$TRACKED" | tail -1
sleep 1
operator_track "$START" || ok=0
confirm_drive c_confirm || ok=0
IFS=, read -r gx gy _ < <(truth "$TRACKED")
by="$("$PY" -c "print(round($gy + $BESIDE_DY, 3))")"
home="$(IFS=,; echo "${DECOY_HOME[*]}")"
run ontrk "$PY" "$HERE/a10_probe.py" watch --seconds 9 --car "$TRACKED" --car "$DECOY" \
  --set-pose "$DECOY,$gx,$by,0@3" "$DECOY,$home@7" --out "$OUT/c_beside.jsonl" | tail -1
[ "${PIPESTATUS[0]}" -eq 0 ] || ok=0
mutate_lines "$OUT/c_beside.jsonl" "$OUT/c_beside_bad.jsonl" \
  'events = [dict(e, ok=True, ambiguous=False, reason=None) if e["src"] == "track" else e for e in events]'
expect_fail "a track that never flagged the decoy beside it" judge decoy-beside --car "$TRACKED" --decoy "$DECOY" \
  "$OUT/c_beside_bad.jsonl" || ok=0
judge decoy-beside --car "$TRACKED" --decoy "$DECOY" "$OUT/c_beside.jsonl" || ok=0
confirm_drive c_reconfirm || ok=0
[ "$ok" -eq 1 ] && pass c || fail c "the decoy"

# ===== g. the Executive
say "===== g. Hive --agents (Baseline planner): the fetch mission's transport stage"
ok=1
if ss -ltn | grep -qE ':(8788|8790|5173) '; then
  say "a Hive port is already taken:"; ss -ltn | grep -E ':(8788|8790|5173) '; ok=0
else
  (
    cd "$HIVE_REPO" || exit 1
    export ROS_DOMAIN_ID=$HIVE_DOMAIN HIVE_AGENT_ROOT="$ROOT" HIVE_DEFAULT_PLANNER=baseline
    echo "\$ (cd $HIVE_REPO && npm run hive -- --agents --no-open)"
    setsid nohup npm run hive -- --agents --no-open >"$OUT/g_hive.log" 2>&1 </dev/null &
    echo $! >"$OUT/g_hive.pid"
  )
  up=0
  for i in $(seq 1 180); do
    curl -s --max-time 2 http://127.0.0.1:8788/api/exec/health >/dev/null 2>&1 && { up=1; say "Executive up after ${i} s"; break; }
    sleep 1
  done
  grep -E '^\[hive\]' "$OUT/g_hive.log" | cut -c1-200 | tail -6
  if [ "$up" -eq 1 ]; then
    echo "\$ python3 scripts/exec_e2e.py --command 'bring the red block to the drop-off zone' --planner baseline --timeout 240"
    ROS_DOMAIN_ID=$HIVE_DOMAIN timeout 300 "$PY" "$HERE/exec_e2e.py" --command "bring the red block to the drop-off zone" \
      --planner baseline --timeout 240 --out "$OUT/g.json" 2>&1 | cut -c1-300 | tail -25
  else
    say "the Executive did not come up in 180 s"; ok=0
  fi
  hive_stop
  ss -ltn | grep -E ':(8788|8790|5173) ' | cut -c1-80
fi
expect_fail "the A9 export (the transport stage names $TRACKED navigate_to)" judge exec --robot "$TRACKED" \
  scripts/tests/fixtures/a10/g_a9_export.json || ok=0
judge exec --robot "$TRACKED" "$OUT/g.json" || ok=0
[ "$ok" -eq 1 ] && pass g || fail g "the Executive's transport stage"

echo "truth at the end: $TRACKED $(truth "$TRACKED")  $OBSERVER $(truth "$OBSERVER")  $DECOY $(truth "$DECOY")"
say "stopping the localizer, both nav stacks and the fleet"
run bash "$HERE/track_down.sh" | tail -1
run bash "$HERE/nav_down.sh" | tail -1
run bash "$HERE/fleet_down.sh" | tail -1
verdict
