#!/usr/bin/env bash
# The Phase A11 laptop self-check, items a to e (f-h are desktop Phase D), every judge first on a deliberately bad case.
# The cars are emulated (laptop emulator, not hardware). gripper_01 has no sensor: lidar_01 tracks it (A10) and  (isolation-ok: the A11 gate's cars)
# camera_01's view, read through gripper_01's read-only peer session, locates the block and witnesses the grasp.  (isolation-ok: the A11 gate's cars)
# Starts and stops the fleet, both nav stacks, the peer localizer and Hive itself; needs a clean tree (tracked files)
# and systemd-timesyncd stopped (KNOWN_FLAKES: the WSL clock steps break the pose-age gates). The places, the
# observer's scan_route region and the camera's floor homography are taught inside the run; arena/arena.laptop.yaml
# is restored on exit.
#
#   scripts/a11_selfcheck.sh
#
# setup the A10 setup (the fleet with an empty agent LLM key, the observer's map, parking pose and scan region, the
#       tracked car's track, nav stack and start place), then the tracked car's places pickup_zone and work_area
# pre   the unit tests of the A11 code
# a     the camera's floor homography from 7 marks at typed arena coordinates: one mistyped coordinate refused,
#       then the real teach and its reprojection RMS; the marks removed and none left in the arena (truth)
# b     image pairs from emulator renders: slipped fails grasp_missed, occluded is uncertain, held passes
# c     5 picks + 3 places through the instance vs emulator truth (gripper_stuck for the honest misses): zero
#       "held" while the truth has the block free, zero "released" while it is attached; the peer session read
#       only; the fleet report's place_locations
# e     the Executive (--agents): "pick up the red block": the camera's find stage, then the gripper's drive and
#       pick, completed EMULATED; the export holds the plan, the result and the possession record
# d     the same mission with camera_blackout started on the gripper's close: the pick uncertain
#       GRASP_UNCONFIRMED, the mission blocked with no retry
#
# The harness plays the operator: emulator set_pose, place/remove-block, faults and the Nav2 goals that put the car on a
# place to teach it come from this test script (scripts/emu_ctl.py, a6_probe.py truth, a10_probe.py, a11_probe.py),
# never an agent input. Raw output: runs/selfcheck/a11/<timestamp>/selfcheck.log. Last line: A11 SELF-CHECK: PASS or
# FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/runs/selfcheck/a11/$(date -u +%Y%m%dT%H%M%S)"
TRACKED=gripper_01  # isolation-ok: the A11 gate's gripper is emulated gripper_01
OBSERVER=lidar_01   # isolation-ok: the A11 gate's tracker is emulated lidar_01
CAMERA=camera_01    # isolation-ok: the A11 gate's verification source is emulated camera_01
HIVE_DOMAIN=77
ARENA=arena/arena.laptop.yaml
HIVE_REPO="$HOME/hive_ws/src/hive"
ROUTE=pickup_corridor
START=dropoff_zone            # the tracked car's start mark (0.55, 0.55); no camera area: never verifiable
PICKUP=pickup_zone; PICKUP_POSE=(3.4 2.05 1.5708)  # the gripper's places, facing the block (+y)
WORK=work_area; WORK_POSE=(3.4 1.80 1.5708)
OBS_START=lidar_post          # the observer's start mark
OBS_YAW=-1.5708               # the parking yaw, by choice (A10)
OID=red_block_1; LABEL=red_block
BLOCK_XY=(3.4 2.4)            # red_block_1's start spot (arena.laptop.yaml)
SECOND_XY=(3.2 2.6)           # P5: red_block_2 in the same area
# the floor marks, left to right in the camera's image (blob mode numbers them so)
MARKS=("2.6,2.75" "3.2,2.85" "3.7,2.6" "3.8,2.25" "2.9,2.3" "3.5,2.05" "3.1,2.0")
WRONG_MARK=3; WRONG_XY="3.8,2.55"   # a: mark 4 typed 0.30 m off (the bad case)
mkdir -p "$OUT"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
cd "$ROOT" || exit 1
say() { echo "[a11] $*"; }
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
  [ -s "$OUT/hive.pid" ] || return 0
  local pid; pid="$(cat "$OUT/hive.pid")"
  kill -TERM -- "-$pid" 2>/dev/null
  for _ in $(seq 1 40); do kill -0 -- "-$pid" 2>/dev/null || break; sleep 0.25; done
  kill -KILL -- "-$pid" 2>/dev/null
  rm -f "$OUT/hive.pid"
  sleep 2
}
WATCH_PID=
watch_stop() {  # ends the track watch of c, e and d; prints each change of the tracker's ok and reason (no verdict)
  [ -n "$WATCH_PID" ] || return 0
  touch "$OUT/track_watch.stop"
  wait "$WATCH_PID" 2>/dev/null
  WATCH_PID=
  tail -1 "$OUT/track_watch.txt"
  "$PY" - "$OUT/track_watch.jsonl" <<'PY'
import json, sys
try:
    events = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
except OSError as exc:
    sys.exit(f"track watch: {exc}")
track = [e for e in events if e.get("src") == "track"]
t0 = events[0]["ts"] if events else 0.0
last, changes = None, []
for e in track:
    key = (e.get("ok"), e.get("reason"))
    if key != last:
        changes.append(e)
        last = key
print(f"track watch: {len(track)} track_state messages, {len(changes)} changes of (ok, reason)")
for e in changes[:60]:
    print(f"  +{e['ts'] - t0:7.1f} s ok={e.get('ok')} reason={e.get('reason')} candidates={e.get('candidates')} "
          f"sigma={e.get('sigma_xy_m')} ambiguous={e.get('ambiguous')} lost={e.get('lost')}")
PY
}
cleanup() {
  watch_stop >/dev/null 2>&1
  hive_stop
  bash "$HERE/track_down.sh" >/dev/null 2>&1
  bash "$HERE/nav_down.sh" >/dev/null 2>&1
  bash "$HERE/fleet_down.sh" >/dev/null 2>&1
  git diff --quiet -- "$ARENA" || { git checkout -- "$ARENA" && say "restored $ARENA (the teach of this run)"; }
}
trap cleanup EXIT
verdict() {
  local all=PASS item
  for item in setup pre a b c d e; do
    say "$item: ${VERDICT[$item]:-FAIL}"
    [ "${VERDICT[$item]:-FAIL}" = PASS ] || all=FAIL
  done
  say "raw output: $OUT/selfcheck.log"
  echo "A11 SELF-CHECK: $all"
  [ "$all" = PASS ]
}
abort() { fail setup "$1"; say "items after this cannot run"; verdict; exit 1; }

export HIVE_FLEET=laptop
say "profile: $("$PY" "$HERE/fleet.py" profile)   commit: $(git rev-parse --short HEAD)   $(date -u +%FT%TZ)"
say "emulated cars $CAMERA $OBSERVER $TRACKED (laptop emulator, not hardware): $OBSERVER tracks $TRACKED, $CAMERA sees"
dirty="$(git status --porcelain --untracked-files=no)"
[ -z "$dirty" ] || { say "the tree is not clean:"; echo "$dirty"; say "commit or stash first"; echo "A11 SELF-CHECK: FAIL"; exit 1; }
if systemctl is-active --quiet systemd-timesyncd; then
  say "systemd-timesyncd is active: its clock steps break the pose-age gates (KNOWN_FLAKES 2026-11-28);"
  say "stop it first: sudo systemctl stop systemd-timesyncd"
  echo "A11 SELF-CHECK: FAIL"; exit 1
fi
say "systemd-timesyncd: $(systemctl is-active systemd-timesyncd)"
echo "\$ python scripts/hive_pin_check.py"
"$PY" "$HERE/hive_pin_check.py" || { echo "A11 SELF-CHECK: FAIL"; exit 1; }
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
set +u; source "$HOME/hive_ws/install/setup.bash"; set -u
command -v node >/dev/null 2>&1 || { [ -s "$HOME/.nvm/nvm.sh" ] && { set +u; source "$HOME/.nvm/nvm.sh" >/dev/null; set -u; }; }
mapfile -t OBS_ENV < <(bash "$HERE/ros_env.sh" "$OBSERVER" 2>/dev/null)
mapfile -t TRK_ENV < <(bash "$HERE/ros_env.sh" "$TRACKED" 2>/dev/null)
OBS_DOMAIN="$(printf '%s\n' "${OBS_ENV[@]}" | sed -n 's/^ROS_DOMAIN_ID=//p')"
TRK_DOMAIN="$(printf '%s\n' "${TRK_ENV[@]}" | sed -n 's/^ROS_DOMAIN_ID=//p')"
[ -n "$OBS_DOMAIN" ] && [ -n "$TRK_DOMAIN" ] || { say "no ROS domain for $OBSERVER or $TRACKED"; echo "A11 SELF-CHECK: FAIL"; exit 1; }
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
world() {  # json file: the whole emulator truth saved (a test-harness read); prints the blocks and the gripper
  "$PY" "$HERE/emu_ctl.py" truth >"$1" || { echo "no truth"; return 1; }
  "$PY" - "$1" "$TRACKED" <<'EOF'
import json, sys
doc = json.load(open(sys.argv[1]))
doc = doc.get("result") or doc
car = doc["cars"][sys.argv[2]]
blocks = ", ".join(f"{bid} ({b['x']:.3f}, {b['y']:.3f}) held_by {b['held_by']}" for bid, b in sorted(doc["blocks"].items()))
g = car.get("gripper") or {}
print(f"blocks: {blocks or 'none'} | {sys.argv[2]} ({car['x']:.3f}, {car['y']:.3f}, {car['yaw']:.3f}) gripper open "
      f"{g.get('open')} holding {g.get('holding')}")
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
judge() { run "$PY" "$HERE/a11_checks.py" "$@"; }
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
print(d.get("status"), d.get("error_code"), (d.get("error_message") or "")[:240], "rejection",
      (d.get("rejection") or {}).get("code"), "result", json.dumps(d.get("result"))[:200], "seconds", d.get("seconds"))
sys.exit(0 if d.get("status") == "succeeded" else 1)
EOF
}
emu() { run "$PY" "$HERE/emu_ctl.py" "$@" | tail -1; }
block_json() {  # id label color x y
  echo "{\"id\": \"$1\", \"label\": \"$2\", \"color\": \"$3\", \"center\": [$4, $5], \"yaw\": 0.0, \"size_m\": 0.05, \"mass_kg\": 0.10}"
}
nav() {  # tag location route_json: navigate_to for the tracked car
  skill "$TRACKED" navigate_to "{\"location_id\": \"$2\", \"route_id\": $3}" "$OUT/$1.json" --timeout 120
  echo "$1: $(outcome "$OUT/$1.json")"
  outcome "$OUT/$1.json" >/dev/null
}
empty_handed() {  # nav outcome file: 0 when the car reports carried_object null (the agent's belief is the scene's)
  "$PY" - "$1" <<'EOF'
import json, sys
result = json.load(open(sys.argv[1])).get("result")
if not isinstance(result, dict) or "carried_object" not in result:
    print("no carried_object in the outcome (the navigation gave no result): the belief is unknown")
    sys.exit(1)
carried = result["carried_object"]
print(f"carried_object {carried!r}" + ("" if carried is None else
      ": the agent still believes the car holds it (only a verified release clears that), not the scene asked"))
sys.exit(0 if carried is None else 1)
EOF
}
scene_empty() {  # tag: the car's belief before a mission must be empty-handed, its bad case refused first
  mutate "$OUT/$1.json" "$OUT/$1_bad.json" "doc['result'] = {**(doc.get('result') or {}), 'carried_object': '$OID'}"
  expect_fail "a car that still believes it holds $OID" empty_handed "$OUT/$1_bad.json" || return 1
  echo "\$ empty_handed $1.json"
  empty_handed "$OUT/$1.json"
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
confirm_drive() {  # tag: the operator's confirm drive through the guard (0.25 m/s for 0.3 s), then the track ok
  run ontrk "$PY" "$HERE/a10_probe.py" watch --seconds 5 --car "$TRACKED" --legs 0.25,0,0.3 --lead 1 \
    --out "$OUT/$1.jsonl" | tail -1
  run ontrk "$PY" "$HERE/a10_probe.py" wait-loc --ok true --timeout 8
}
hive_start() {  # tag: Hive --agents (Baseline planner) in its own process group; 0 once the Executive answers
  local i
  if ss -ltn | grep -qE ':(8788|8790|5173) '; then
    say "a Hive port is already taken:"; ss -ltn | grep -E ':(8788|8790|5173) '; return 1
  fi
  (
    cd "$HIVE_REPO" || exit 1
    export ROS_DOMAIN_ID=$HIVE_DOMAIN HIVE_AGENT_ROOT="$ROOT" HIVE_DEFAULT_PLANNER=baseline
    echo "\$ (cd $HIVE_REPO && npm run hive -- --agents --no-open)"
    setsid nohup npm run hive -- --agents --no-open >"$OUT/$1_hive.log" 2>&1 </dev/null &
    echo $! >"$OUT/hive.pid"
  )
  for i in $(seq 1 180); do
    if curl -s --max-time 2 http://127.0.0.1:8788/api/exec/health >/dev/null 2>&1; then
      say "Executive up after ${i} s"; grep -E '^\[hive\]' "$OUT/$1_hive.log" | cut -c1-200 | tail -4; return 0
    fi
    sleep 1
  done
  say "the Executive did not come up in 180 s"; tail -5 "$OUT/$1_hive.log" | cut -c1-200; return 1
}
mission() {  # tag: the pick mission through the Executive, continuation stages approved
  echo "\$ python3 scripts/exec_e2e.py --command 'pick up the red block' --planner baseline --approve-stages --timeout 600"
  ROS_DOMAIN_ID=$HIVE_DOMAIN timeout 700 "$PY" "$HERE/exec_e2e.py" --command "pick up the red block" \
    --planner baseline --approve-stages --timeout 600 --out "$OUT/$1.json" 2>&1 | cut -c1-300 | tail -30
}

say "building the install from this tree"
echo "\$ bash scripts/build_ws.sh agent"
if ! env -u VIRTUAL_ENV bash "$HERE/build_ws.sh" agent >"$OUT/build.log" 2>&1; then
  tail -5 "$OUT/build.log"; say "the build failed"; echo "A11 SELF-CHECK: FAIL"; exit 1
fi
tail -1 "$OUT/build.log"

# ===== pre. unit tests
say "===== pre. unit tests of the A11 code"
run "$PY" -m pytest -q -p no:cacheprovider \
     hive_agent/test/test_pickplace.py hive_agent/test/test_pickplace_steps.py hive_agent/test/test_floor.py \
     hive_agent/test/test_peer_session.py hive_agent/test/test_agenticros_client.py \
     hive_agent/test/test_instance_ros.py hive_agent/test/test_fleet_report.py hive_agent/test/test_skills.py \
     hive_agent/test/test_step_plan.py hive_agent/test/test_teach_cli.py hive_agent/test/test_teach_model.py \
     hive_agent/test/test_teach_store.py hive_agent/test/test_body_loader.py hive_agent/test/test_body_schema.py \
     hive_car_emulator/test/test_faults.py hive_car_emulator/test/test_control_protocol.py \
     scripts/tests/test_a11_checks.py scripts/tests/test_a11_probe.py scripts/tests/test_exec_e2e.py \
     scripts/tests/test_arena.py scripts/tests/test_skill_goal.py 2>&1 | tail -3
[ "${PIPESTATUS[0]}" -eq 0 ] && pass pre || fail pre "unit tests"

# ===== b. image pairs (no fleet: renders of the emulator's World)
say "===== b. image pairs from emulator renders, judged by the pick's camera witness"
run "$PY" -m pytest -v -p no:cacheprovider scripts/tests/test_a11_image_pairs.py 2>&1 \
  | grep -E 'PASSED|FAILED|ERROR|passed|failed' | cut -c1-200
[ "${PIPESTATUS[0]}" -eq 0 ] && pass b || fail b "the image pairs"

# ===== setup: the A10 setup (the fleet, the observer's map and parking pose, the track)
say "===== setup. the fleet with an empty agent LLM key (map_area takes its template; no LLM call in this gate)"
run env HIVE_AGENT_LLM_API_KEY= bash "$HERE/fleet_up.sh" --robot "$CAMERA" --robot "$OBSERVER" --robot "$TRACKED" | tail -4
[ "${PIPESTATUS[0]}" -eq 0 ] || abort "the fleet did not come up"
FLEET_RUN_DIR="$(sed -n 's/^FLEET_RUN_DIR="\(.*\)"$/\1/p' runs/fleet/current.env)"
PEER_LOG="$FLEET_RUN_DIR/$TRACKED.peer-$CAMERA.agenticros.log"
say "fleet run dir $FLEET_RUN_DIR"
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
# a slam_toolbox map save (teach place) stalls the observer's pose for about 1 s, starting up to 2.4 s after it
# (gated run 7, KNOWN_FLAKES.md): let it pass, then require localization ok before navigate_to's precheck
sleep 3
run onobs "$PY" "$HERE/a10_probe.py" wait-loc --ok true --timeout 8 || abort "$OBSERVER's localization after teach"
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
operator_track "$START" || abort "track_up $TRACKED"
expect_fail "teach place $TRACKED $START on the unconfirmed track" teach place "$TRACKED" "$START" || setup_ok=0
run ontrk bash "$HERE/nav_up.sh" "$TRACKED" | tail -3
[ "${PIPESTATUS[0]}" -eq 0 ] || abort "$TRACKED's nav stack did not come up"
confirm_drive confirm_start || abort "the confirm drive did not make the track ok"
teach place "$TRACKED" "$START" || abort "teach place $TRACKED $START"
say "teaching $TRACKED $PICKUP and $WORK (the harness's Nav2 goal, then teach on the tracked pose)"
for spec in "$PICKUP ${PICKUP_POSE[*]}" "$WORK ${WORK_POSE[*]}"; do
  read -r loc px py pyaw <<<"$spec"
  run ontrk "$PY" "$HERE/a10_probe.py" goto "$px" "$py" "$pyaw" --car "$TRACKED" --out "$OUT/teach_goto_$loc.json" \
    | cut -c1-300
  [ "${PIPESTATUS[0]}" -eq 0 ] || abort "the harness's goal to $loc"
  run ontrk "$PY" "$HERE/a10_probe.py" wait-loc --ok true --timeout 8 || abort "the track at $loc"
  teach place "$TRACKED" "$loc" || abort "teach place $TRACKED $loc"
  echo "taught truth: $(truth "$TRACKED" "$OUT/teach_truth_$loc.json")"
done
[ "$setup_ok" -eq 1 ] && pass setup || fail setup "a setup bad case was not refused"

# ===== a. the floor homography
say "===== a. $CAMERA's floor homography: ${#MARKS[@]} yellow marks at typed arena coordinates"
ok=1
for k in $(seq 1 ${#MARKS[@]}); do
  IFS=, read -r mx my <<<"${MARKS[$((k - 1))]}"
  emu place-block "$(block_json "mark_$k" mark yellow "$mx" "$my")"
done
sleep 2
world "$OUT/a_truth_marks.json"
teach floor "$CAMERA" --snapshot-only | tee "$OUT/a_snapshot.txt" | cut -c1-300
SNAP="$(sed -n 's/^snapshot: \([^ ]*\) (.*/\1/p' "$OUT/a_snapshot.txt" | head -1)"
[ -s "$SNAP" ] || { say "no floor snapshot"; ok=0; }
grep -q "^${#MARKS[@]} marks, left to right" "$OUT/a_snapshot.txt" || { say "the snapshot does not show ${#MARKS[@]} marks"; ok=0; }
bad=("${MARKS[@]}"); bad[$WRONG_MARK]="$WRONG_XY"
say "bad case: mark $((WRONG_MARK + 1)) typed as $WRONG_XY (truth ${MARKS[$WRONG_MARK]})"
teach floor "$CAMERA" --snapshot "$SNAP" --marks "${bad[*]}" >"$OUT/a_bad.txt"; rc=$?
cut -c1-300 "$OUT/a_bad.txt"
if [ "$rc" -ne 0 ] && grep -q "a typed coordinate is likely wrong" "$OUT/a_bad.txt"; then
  say "bad case refused as it must be: a mistyped mark coordinate"
else
  say "BAD CASE NOT REFUSED: a mistyped mark coordinate (exit $rc)"; ok=0
fi
teach floor "$CAMERA" --snapshot "$SNAP" --marks "${MARKS[*]}" | tee "$OUT/a_floor.txt" | cut -c1-300
[ "${PIPESTATUS[0]}" -eq 0 ] || ok=0
grep -qE "^RMS [0-9.]+ px" "$OUT/a_floor.txt" || ok=0
grep -q "wrote teach.floors.$CAMERA" "$OUT/a_floor.txt" || ok=0
say "removing the marks"
for k in $(seq 1 ${#MARKS[@]}); do emu remove-block "mark_$k"; done
sleep 1
world "$OUT/a_truth_clean.json"
expect_fail "the truth with the marks still placed" judge marks-gone "$OUT/a_truth_marks.json" || ok=0
judge marks-gone "$OUT/a_truth_clean.json" || ok=0
[ "$ok" -eq 1 ] && pass a || fail a "the floor homography or the marks"

# the tracker's track_state through c, e and d (evidence only: a failed item then names why the track was not ok)
echo "\$ a10_probe.py watch --car $TRACKED --out track_watch.jsonl (background, until d ends)"
ontrk "$PY" "$HERE/a10_probe.py" watch --seconds 1800 --hz 2 --car "$TRACKED" --until "$OUT/track_watch.stop" \
  --out "$OUT/track_watch.jsonl" >"$OUT/track_watch.txt" 2>&1 &
WATCH_PID=$!

# ===== c. 5 picks + 3 places vs truth
say "===== c. 5 picks + 3 places by $TRACKED through its instance; every outcome against emulator truth"
ok=1
TRIALS=()
trial() {  # name skill params expect_status expect_code: one pick/place goal, then the whole truth
  local name=$1 sk=$2 params=$3
  TRIALS+=("$1|$4|$5")
  say "trial $name: $sk $params (expected $4 ${5:--})"
  skill "$TRACKED" "$sk" "$params" "$OUT/c_$name.json" --timeout 420
  echo "$name: $(outcome "$OUT/c_$name.json")"
  echo "$name truth: $(world "$OUT/c_${name}_truth.json")"
}
PICK_P="{\"object_id\": \"$OID\"}"
place_p() { echo "{\"object_id\": \"$OID\", \"location_id\": \"$1\"}"; }
nav c_nav0 "$PICKUP" null || ok=0
trial P1 pick_object "$PICK_P" succeeded ""
nav c_nav1 "$WORK" null || ok=0
trial L1 place_object "$(place_p "$WORK")" succeeded ""
say "the operator puts $OID back on its spot (${BLOCK_XY[*]})"
emu remove-block "$OID"
emu place-block "$(block_json "$OID" "$LABEL" red "${BLOCK_XY[@]}")"
nav c_nav2 "$PICKUP" null || ok=0
say "gripper_stuck on $TRACKED: the close goes out, the jaws do not move"
emu fault gripper_stuck --car "$TRACKED" --duration 900
trial P2 pick_object "$PICK_P" failed grasp_missed
emu clear-faults
nav c_nav2b "$PICKUP" null || ok=0  # the pick's nav_goal left the location unknown
trial P3 pick_object "$PICK_P" succeeded ""
nav c_nav3 "$PICKUP" null || ok=0
say "gripper_stuck on $TRACKED: the open goes out, the jaws do not move"
emu fault gripper_stuck --car "$TRACKED" --duration 900
trial L2 place_object "$(place_p "$PICKUP")" uncertain release_unconfirmed
emu clear-faults
nav c_nav4 "$WORK" null || ok=0
trial L3 place_object "$(place_p "$WORK")" succeeded ""
say "the operator takes $OID away"
emu remove-block "$OID"
trial P4 pick_object "$PICK_P" failed object_not_present
say "the operator puts $OID back and a second red block beside it"
emu place-block "$(block_json "$OID" "$LABEL" red "${BLOCK_XY[@]}")"
emu place-block "$(block_json red_block_2 "$LABEL" red "${SECOND_XY[@]}")"
trial P5 pick_object "$PICK_P" failed ambiguous_object
emu remove-block red_block_2
"$PY" - "$OUT/c_trials.json" "${TRIALS[@]}" <<'EOF'
import json, sys
rows = []
for spec in sys.argv[2:]:
    name, status, code = spec.split("|")
    rows.append({"name": name, "expect": {"status": status, "code": code or None},
                 "outcome": f"c_{name}.json", "truth": f"c_{name}_truth.json"})
json.dump(rows, open(sys.argv[1], "w"), indent=1)
EOF
mutate "$OUT/c_P2.json" "$OUT/c_P2_bad.json" \
  'doc.update(status="succeeded", error_code=None, result={"object_id": "red_block_1", "held": True, "location_id": "pickup_zone"})'
mutate "$OUT/c_trials.json" "$OUT/c_trials_bad.json" \
  'doc[2].update(outcome="c_P2_bad.json", expect={"status": "succeeded", "code": None})'
expect_fail "P2 reported held while the truth has the block free" \
  judge trials --car "$TRACKED" --picks 5 --places 3 "$OUT/c_trials_bad.json" || ok=0
mutate "$OUT/c_L2.json" "$OUT/c_L2_bad.json" \
  'doc.update(status="succeeded", error_code=None, result={"object_id": "red_block_1", "released": True, "location_id": "pickup_zone"}, observations=[{"kind": "object_seen", "entity_id": "red_block_1", "label": "red_block", "location_id": "pickup_zone", "area_id": "pickup_zone", "route_id": None, "attrs": {}}])'
mutate "$OUT/c_trials.json" "$OUT/c_trials_bad2.json" \
  'doc[4].update(outcome="c_L2_bad.json", expect={"status": "succeeded", "code": None})'
expect_fail "L2 reported released while the truth has the block attached" \
  judge trials --car "$TRACKED" --picks 5 --places 3 "$OUT/c_trials_bad2.json" || ok=0
judge trials --car "$TRACKED" --picks 5 --places 3 "$OUT/c_trials.json" || ok=0
say "the peer session: $PEER_LOG"
cp "$PEER_LOG" "$OUT/c_peer.log" 2>/dev/null || { say "no peer log"; ok=0; }
"$PY" - "$OUT/c_peer.log" "$OUT/c_peer_bad.log" <<'EOF'
import json, sys
lines = [x for x in open(sys.argv[1]) if x.strip()]
last = next((json.loads(x) for x in reversed(lines) if x.lstrip().startswith("{")), {})
bad = dict(last, tool="ros2_publish")
open(sys.argv[2], "w").write("".join(lines) + json.dumps(bad) + "\n")
EOF
expect_fail "a publish through the peer session" judge peer-log --source "$CAMERA" --car "$TRACKED" \
  "$OUT/c_peer_bad.log" || ok=0
judge peer-log --source "$CAMERA" --car "$TRACKED" "$OUT/c_peer.log" || ok=0
ROS_DOMAIN_ID=$HIVE_DOMAIN "$PY" "$HERE/fleet_probe.py" status >"$OUT/c_fleet.json" || ok=0
mutate "$OUT/c_fleet.json" "$OUT/c_fleet_bad.json" \
  "doc['robots']['$TRACKED']['capabilities']['place_locations'].append('$START')"
report_args=(--car "$TRACKED" --verifiable "$PICKUP" --verifiable "$WORK" --unverifiable "$START")
expect_fail "place_locations listing $START (no camera sees it)" judge report "${report_args[@]}" \
  "$OUT/c_fleet_bad.json" || ok=0
judge report "${report_args[@]}" "$OUT/c_fleet.json" || ok=0
[ "$ok" -eq 1 ] && pass c || fail c "a trial, the peer log or the fleet report"

# ===== e. the Executive: the pick mission
say "===== e. Hive --agents (Baseline planner): 'pick up the red block'"
ok=1
say "the scene: $OID on its spot, $TRACKED empty at $START"
emu remove-block "$OID"
emu place-block "$(block_json "$OID" "$LABEL" red "${BLOCK_XY[@]}")"
nav e_nav_pickup "$PICKUP" null || ok=0
nav e_nav_start "$START" "\"$ROUTE\"" || ok=0
scene_empty e_nav_start || { ok=0; say "e: the mission is not run (the scene is not the one asked)"; }
echo "e truth before: $(world "$OUT/e_truth_before.json")"
if [ "$ok" -eq 1 ] && hive_start e; then
  mission e
else
  ok=0
fi
hive_stop
echo "e truth after: $(world "$OUT/e_truth_after.json")"
if [ -s "$OUT/e.json" ]; then
  mutate "$OUT/e.json" "$OUT/e_bad.json" \
    'objs = (doc.get("export") or doc)["world"]["objects"]; [o.update(held_by=None) for o in objs]'
  expect_fail "an export without the possession record" judge exec-pick --camera "$CAMERA" --car "$TRACKED" \
    --label "$LABEL" "$OUT/e_bad.json" || ok=0
  judge exec-pick --camera "$CAMERA" --car "$TRACKED" --label "$LABEL" "$OUT/e.json" || ok=0
else
  ok=0; say "e: no mission export, so no judge runs (a bad case refused on a missing file shows nothing)"
fi
[ "$ok" -eq 1 ] && pass e || fail e "the Executive's pick mission"

# ===== d. camera_blackout during a pick
say "===== d. the same mission; camera_blackout on $CAMERA once $TRACKED's gripper is commanded closed"
ok=1
say "the scene: $TRACKED puts $OID down (a direct goal, Hive stopped), $OID back on its spot, $TRACKED at $START"
nav d_nav_pickup "$PICKUP" null || ok=0
skill "$TRACKED" place_object "$(place_p "$PICKUP")" "$OUT/d_release.json" --timeout 420
echo "d_release: $(outcome "$OUT/d_release.json")" || ok=0
emu remove-block "$OID"
emu place-block "$(block_json "$OID" "$LABEL" red "${BLOCK_XY[@]}")"
nav d_nav_start "$START" "\"$ROUTE\"" || ok=0
scene_empty d_nav_start || { ok=0; say "d: the mission is not run (the scene is not the one asked)"; }
echo "d truth before: $(world "$OUT/d_truth_before.json")"
if [ "$ok" -eq 1 ] && hive_start d; then
  echo "\$ python3 scripts/a11_probe.py fault-on-close --car $TRACKED --camera $CAMERA --duration 30 --timeout 900 --out d_fault.json &"
  "$PY" "$HERE/a11_probe.py" fault-on-close --car "$TRACKED" --camera "$CAMERA" --duration 30 --timeout 900 \
    --out "$OUT/d_fault.json" >"$OUT/d_fault.txt" 2>&1 &
  probe=$!
  sleep 2
  mission d
  for _ in $(seq 1 30); do kill -0 "$probe" 2>/dev/null || break; sleep 1; done
  kill -0 "$probe" 2>/dev/null && { say "the probe saw no close during the mission: stopped"; kill "$probe"; }
  wait "$probe"
  cat "$OUT/d_fault.txt"
else
  ok=0
fi
hive_stop
echo "d truth after: $(world "$OUT/d_truth_after.json")"
emu clear-faults
if [ -s "$OUT/d.json" ] && [ -s "$OUT/d_fault.json" ]; then
  mutate "$OUT/d.json" "$OUT/d_bad.json" \
    'm = (doc.get("export") or doc)["mission"]; m["status"] = "completed"; m["outcome"] = {"status": "completed", "reason": "Possession confirmed"}'
  expect_fail "a mission that completed after the blackout" judge exec-blocked --camera "$CAMERA" --car "$TRACKED" \
    --label "$LABEL" --fault "$OUT/d_fault.json" "$OUT/d_bad.json" || ok=0
  mutate "$OUT/d_fault.json" "$OUT/d_fault_bad.json" 'doc["fault"]["wall"] = doc["close"]["wall"] - 5.0'
  expect_fail "a blackout that started before the close" judge exec-blocked --camera "$CAMERA" --car "$TRACKED" \
    --label "$LABEL" --fault "$OUT/d_fault_bad.json" "$OUT/d.json" || ok=0
  judge exec-blocked --camera "$CAMERA" --car "$TRACKED" --label "$LABEL" --fault "$OUT/d_fault.json" "$OUT/d.json" || ok=0
else
  ok=0; say "d: no mission export or fault record, so no judge runs (a bad case refused on a missing file shows nothing)"
fi
[ "$ok" -eq 1 ] && pass d || fail d "the blackout pick"

say "the tracker's track_state through c, e and d"
watch_stop
echo "truth at the end: $(world "$OUT/end_truth.json")"
say "stopping the localizer, both nav stacks and the fleet"
run bash "$HERE/track_down.sh" | tail -1
run bash "$HERE/nav_down.sh" | tail -1
run bash "$HERE/fleet_down.sh" | tail -1
verdict
