#!/usr/bin/env bash
# The Phase A13 laptop self-check, items a to h (i to k are the desktop CAM session), every judge first on a
# deliberately bad case. The car is emulated (laptop emulator, not hardware): the camera car alone, with no pose, no
# gripper and no lidar. Starts and stops the fleet (fleet_up.sh --conformance --robot <the camera car>); needs a clean
# tree (tracked files). The approach stop and the camera's work_area and pickup_zone are taught inside the run at the
# start mark; arena/arena.laptop.yaml is restored on exit.
#
#   scripts/a13_selfcheck.sh
#
# setup the fleet with an empty agent LLM key, then the in-run teach: the approach stop (its bad case first: two
#       blobs in view), then the camera's areas at the start mark (they record the camera pose epoch)
# a     the unit tests: the phase's bad cases by name first, then the A13 test files whole
# b     the pilot thresholds: DECISIONS.md at HEAD holds the numbers scripts/a13_checks.py judges with
# c     search: red_block_1 0.45 m straight behind the car, found and centred within the tolerance (truth); only a
#       green block in the field: object_not_present, no forward /cmd_vel, and every bearing in some image (truth)
# e     camera home: after c's searches inspect_area refused camera_moved; the car 0.10 m off its mark: camera-home
#       REFUSED with its offset, inspect_area still camera_moved; back on the mark: PASS, then inspect_area found or
#       not as the truth says
# g     Hive's fleet_report.py on the live report while the camera has moved (run inside e, before the home)
# d     approach: 5 runs (start gaps 0.46 to 1.81 m, start bearings -30 to +18 deg) stop within the committed error
#       of the taught standoff (truth); the block taken out of view mid-approach: target_lost and at rest within the
#       guard's deadman + 0.5 s; two red blocks: ambiguous_object with no motion; a cancel mid-approach: canceled, at
#       rest within 1.0 s
# f     the console: the phase's seven requests through the deterministic parser (two sessions, camera-home between),
#       then the same seven plus five free ones through the LLM when one is configured (its key is never printed)
# h     regressions: A11's pick/place unit tests, check_isolation.sh, the rule-7 grep, then (the fleet down)
#       a2_selfcheck.sh and the full suite
#
# The harness plays the operator: emulator set_pose, place/remove-block and the cancel come from this script
# (scripts/emu_ctl.py, scripts/a13_checks.py, which also reads the truth), never an agent input. Raw output:
# runs/selfcheck/a13/<timestamp>/selfcheck.log. Last line: A13 SELF-CHECK: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/runs/selfcheck/a13/$(date -u +%Y%m%dT%H%M%S)"
CAMERA=camera_01  # isolation-ok: the A13 gate's car is emulated camera_01
RULE7='camera_01|lidar_01|gripper_01'  # isolation-ok: the rule-7 grep's own pattern (phase text)
HIVE_DOMAIN=77
ARENA=arena/arena.laptop.yaml
HIVE_REPO="$HOME/hive_ws/src/hive"
OID=red_block_1; LABEL=red_block
BLOCK_XY=(3.4 2.4)          # red_block_1's start spot (arena.laptop.yaml)
START=(1.8 2.5 0)           # the camera car's start mark (the centre of camera_post), facing +x
OFF_MARK=(1.8 2.6 0)        # e: 0.10 m beside the mark
STANDOFF=0.30               # the taught approach standoff (m)
STOP_XY=(2.255 2.5)         # the block centre with its near face STANDOFF ahead of the car's front at START (1.93 m)
SECOND_XY=(3.4 2.7)         # red_block_2 beside red_block_1, both in view from START
BEHIND_XY=(1.35 2.5)        # c: 0.45 m straight behind the start mark, clear of the divider wall at x 1.2
GREEN_XY=(3.4 2.4)          # c: the green decoy on red_block_1's spot
LOST_TO="0.4,2.5"           # d: behind the divider wall, out of every view
TRIGGER_M=0.30              # d: the car this far from its start, wheels turning, when the block leaves / the cancel
# d: "x y offset_deg": the car at (x, y) turned offset_deg left of facing BLOCK_XY (start gaps 1.45, 1.06, 0.46, 1.09,
# 1.81 m; camera bearings of the block about -4, -11, +18, -30, +13 deg; the pilot's starts, DECISIONS 2026-12-03)
APPROACHES=("1.8 2.5 3.81" "2.2 2.7 10" "3.0 1.9 -15" "2.0 2.2 28" "1.4 2.6 -12")
WORK_POLY="0,252 639,252 639,176 578,169 225,169 0,239"   # the committed image polygons of the camera's areas
PICKUP_POLY="531,192 443,171 245,171 193,192"
SEARCH_TIMEOUT=132; APPROACH_TIMEOUT=170; INSPECT_TIMEOUT=60  # bound + 10 s as the console (timeouts_check: 121.5,
                                                              # 160; inspect_area the catalog's 60)
mkdir -p "$OUT"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
cd "$ROOT" || exit 1
say() { echo "[a13] $*"; }
run() { echo "\$ $*" >&2; "$@"; }
declare -A VERDICT
pass() { VERDICT[$1]=PASS; say "ITEM $1: PASS"; }
fail() { VERDICT[$1]=FAIL; say "ITEM $1: FAIL - $2"; }
expect_refused() {  # name, pattern, command...: the bad case must be refused, and for the reason the pattern names
  local name="$1" pattern="$2" text; shift 2
  echo "\$ $* (bad case)"
  if text="$("$@" 2>&1)"; then echo "$text"; say "BAD CASE NOT REFUSED: $name"; return 1; fi
  echo "$text"
  grep -qE "$pattern" <<<"$text" || { say "BAD CASE REFUSED FOR ANOTHER REASON (no /$pattern/): $name"; return 1; }
  say "bad case refused as it must be, for its reason (/$pattern/): $name"; return 0
}
cleanup() {
  bash "$HERE/fleet_down.sh" >/dev/null 2>&1
  git diff --quiet -- "$ARENA" || { git checkout -- "$ARENA" && say "restored $ARENA (the teach of this run)"; }
}
trap cleanup EXIT
verdict() {
  local all=PASS item
  for item in setup a b c d e f g h; do
    say "$item: ${VERDICT[$item]:-FAIL}"
    [ "${VERDICT[$item]:-FAIL}" = PASS ] || all=FAIL
  done
  say "raw output: $OUT/selfcheck.log"
  echo "A13 SELF-CHECK: $all"
  [ "$all" = PASS ]
}
abort() { fail setup "$1"; say "items after this cannot run"; verdict; exit 1; }

export HIVE_FLEET=laptop
say "profile: $("$PY" "$HERE/fleet.py" profile)   commit: $(git rev-parse --short HEAD)   $(date -u +%FT%TZ)"
say "emulated car $CAMERA (laptop emulator, not hardware): a camera and a guarded base, no pose, gripper or lidar"
dirty="$(git status --porcelain --untracked-files=no)"
[ -z "$dirty" ] || { say "the tree is not clean:"; echo "$dirty"; say "commit or stash first"; echo "A13 SELF-CHECK: FAIL"; exit 1; }
say "systemd-timesyncd: $(systemctl is-active systemd-timesyncd) (no pose-age gate here; a clock step would show as SENSOR_STALE)"
echo "\$ python scripts/hive_pin_check.py"
"$PY" "$HERE/hive_pin_check.py" || { echo "A13 SELF-CHECK: FAIL"; exit 1; }
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
set +u; source "$HOME/hive_ws/install/setup.bash"; set -u
# teach and camera-home read the camera through the car's AgenticROS server (node)
command -v node >/dev/null 2>&1 || { [ -s "$HOME/.nvm/nvm.sh" ] && { set +u; source "$HOME/.nvm/nvm.sh" >/dev/null; set -u; }; }
command -v node >/dev/null 2>&1 || { say "node is not on PATH (nvm)"; echo "A13 SELF-CHECK: FAIL"; exit 1; }
say "node $(node --version)"
mutate() {  # in, out, python statement on `doc`: a deliberately bad copy of an evidence file
  "$PY" - "$1" "$2" "$3" <<'EOF'
import json, sys
doc = json.load(open(sys.argv[1]))
exec(sys.argv[3])
json.dump(doc, open(sys.argv[2], "w"))
EOF
}
mutate_turns() {  # in, out, python statement on `turns`: a deliberately bad copy of a console log (JSON lines)
  "$PY" - "$1" "$2" "$3" <<'EOF'
import json, sys
turns = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
exec(sys.argv[3])
open(sys.argv[2], "w", encoding="utf-8").write("".join(json.dumps(t) + "\n" for t in turns))
EOF
}
emu() { run "$PY" "$HERE/emu_ctl.py" "$@" | tail -1; }
block_json() {  # id label color x y
  echo "{\"id\": \"$1\", \"label\": \"$2\", \"color\": \"$3\", \"center\": [$4, $5], \"yaw\": 0.0, \"size_m\": 0.05, \"mass_kg\": 0.10}"
}
judge() { run "$PY" "$HERE/a13_checks.py" judge "$@"; }
pose() { run "$PY" "$HERE/a13_checks.py" pose "$CAMERA" "$@"; }
at_start() { emu reset; pose "${START[@]}"; }
pose_at() {  # x y offset_deg: the car at (x, y) turned offset_deg left of facing BLOCK_XY
  local yaw
  yaw="$("$PY" -c 'import math, sys; x, y, o, bx, by = map(float, sys.argv[1:]); print(round(math.degrees(math.atan2(by - y, bx - x)) + o, 2))' "$1" "$2" "$3" "${BLOCK_XY[@]}")"
  pose "$1" "$2" "$yaw"
}
geo() { echo "truth: $("$PY" "$HERE/a13_checks.py" geo "$CAMERA" "$OID")"; }
goal() {  # tag skill params timeout [run driver args...]: one goal through the instance, truth and /cmd_vel recorded
  local tag=$1 skill=$2 params=$3 timeout=$4; shift 4
  echo "\$ python3 scripts/a13_checks.py run --out ${OUT#"$ROOT"/}/$tag.json --car $CAMERA --block $OID $* -- $CAMERA $skill '$params' --timeout $timeout"
  "$PY" "$HERE/a13_checks.py" run --out "$OUT/$tag.json" --car "$CAMERA" --block "$OID" "$@" -- \
    "$CAMERA" "$skill" "$params" --timeout "$timeout" 2>&1 | cut -c1-420
  [ -s "$OUT/$tag.json" ]
}
teach() {  # hive-agent teach args...: its whole output (a refusal goes to stderr first) and its exit status
  echo "\$ scripts/hive-agent teach $*"
  "$HERE/hive-agent" teach "$@" </dev/null 2>&1
}
home() {  # tag: camera-home of the camera car, its record saved to OUT/tag.json; exit 0 on PASS
  echo "\$ python3 scripts/operator_tools.py camera-home $CAMERA --out ${OUT#"$ROOT"/}/$1.json"
  "$PY" "$HERE/operator_tools.py" camera-home "$CAMERA" --out "$OUT/$1.json" 2>&1 | grep -v '^{' | cut -c1-300
  return "${PIPESTATUS[0]}"
}
home_doc() {  # tag verdict: the measured offset and inliers of a camera-home record; exit 1 unless it is that verdict
  "$PY" - "$OUT/$1.json" "$2" <<'EOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError) as exc:
    sys.exit(f"no camera-home record: {exc}")
print(f"camera-home record: {d.get('verdict')}, offset_px {d.get('offset_px')}, {d.get('inliers')} inliers of "
      f"{d.get('matches')} matches (max_offset_px {d.get('max_offset_px')}, min_matches {d.get('min_matches')}), "
      f"epoch {d.get('epoch_before')} -> {d.get('epoch')}, reference {(d.get('reference') or {}).get('what')}")
if d.get("verdict") != sys.argv[2]:
    sys.exit(f"the verdict is {d.get('verdict')}, not {sys.argv[2]}")
if d.get("offset_px") is None:
    sys.exit("no measured offset in the record")
EOF
}
feed() {  # requests_file: its lines, PACE_S seconds apart when PACE_S is set (the LLM provider's tokens-per-minute cap)
  if [ -z "${PACE_S:-}" ]; then cat "$1"; return; fi
  local line
  while IFS= read -r line; do printf '%s\n' "$line"; sleep "$PACE_S"; done <"$1"
}
console() {  # tag requests_file [console args...]: one console session on piped requests; its log copied to OUT/tag.jsonl
  local tag=$1 requests=$2 rc log; shift 2
  echo "\$ python3 scripts/agent_console.py $CAMERA $* < ${requests#"$ROOT"/}${PACE_S:+ (one request every $PACE_S s)}"
  sed 's/^/  request: /' "$requests"
  feed "$requests" | ROS_DOMAIN_ID=$HIVE_DOMAIN timeout 1500 "$PY" "$HERE/agent_console.py" "$CAMERA" "$@" >"$OUT/$tag.txt" 2>&1
  rc=${PIPESTATUS[1]}
  cut -c1-300 "$OUT/$tag.txt"
  log="$(sed -n 's/.*; log \(.*\.jsonl\)$/\1/p' "$OUT/$tag.txt" | head -1)"
  [ -n "$log" ] && [ -s "$log" ] || { say "no console log for $tag"; return 1; }
  cp "$log" "$OUT/$tag.jsonl"
  [ -s "${log%.jsonl}.llm.jsonl" ] && cp "${log%.jsonl}.llm.jsonl" "$OUT/$tag.llm.jsonl"
  say "console exit $rc, log $log"
  return "$rc"
}
llm_model() {  # the model of the console's LLM when one is configured (.env or the environment), else nothing
  "$PY" - <<'EOF'
import os, sys
from pathlib import Path
sys.path.insert(0, "hive_agent")
from hive_agent.llm import client as lc
try:
    config = lc.load_config(os.environ, Path(".env"))
except lc.LlmError as exc:
    print(f"malformed LLM setting: {exc}", file=sys.stderr)
    sys.exit(0)
print(config.model if config else "")
EOF
}

say "building the install from this tree"
echo "\$ bash scripts/build_ws.sh agent"
if ! env -u VIRTUAL_ENV bash "$HERE/build_ws.sh" agent >"$OUT/build.log" 2>&1; then
  tail -5 "$OUT/build.log"; say "the build failed"; echo "A13 SELF-CHECK: FAIL"; exit 1
fi
tail -1 "$OUT/build.log"

# ===== a. unit tests, the phase's bad cases first
say "===== a. unit tests: the phase's bad cases by name, then the A13 test files whole"
run "$PY" -m pytest -v -p no:cacheprovider \
  hive_agent/test/test_seek.py::test_bad_search_a_frozen_camera_is_stale \
  hive_agent/test/test_seek.py::test_bad_search_a_stale_camera_before_any_move_fails \
  hive_agent/test/test_seek.py::test_bad_search_a_camera_that_goes_stale_after_a_move_is_uncertain \
  hive_agent/test/test_seek.py::test_bad_approach_a_camera_that_goes_stale_mid_approach_is_uncertain_and_stops \
  hive_agent/test/test_seek.py::test_bad_approach_a_block_taken_away_stops_the_car_target_lost \
  hive_agent/test/test_seek.py::test_bad_search_two_blocks_in_view_is_ambiguous_and_nothing_moves \
  hive_agent/test/test_seek.py::test_bad_approach_two_blocks_in_view_is_ambiguous_and_nothing_moves \
  hive_agent/test/test_seek.py::test_bad_approach_a_second_block_mid_approach_stops_ambiguous \
  hive_agent/test/test_seek.py::test_bad_approach_without_a_taught_stop_is_approach_untaught \
  hive_agent/test/test_seek.py::test_bad_approach_without_a_taught_stop_fails_untaught \
  hive_agent/test/test_camera_pose.py::test_the_camera_skills_refuse_an_area_of_another_epoch \
  hive_agent/test/test_camera_pose.py::test_the_camera_skills_refuse_an_area_taught_before_epochs \
  hive_agent/test/test_camera_pose.py::test_the_epoch_changing_after_acceptance_fails_the_attempt_before_the_snapshot \
  hive_agent/test/test_pickplace.py::test_a_pick_through_a_moved_camera_is_camera_moved \
  hive_agent/test/test_pickplace.py::test_a_place_through_a_moved_camera_is_unverifiable \
  hive_agent/test/test_pickplace.py::test_a_camera_moved_after_the_close_leaves_the_grasp_uncertain \
  hive_agent/test/test_pickplace.py::test_a_camera_moved_after_the_open_leaves_the_release_uncertain \
  scripts/tests/test_agent_console.py::test_bad_an_llm_choice_outside_the_option_list_never_reaches_the_instance \
  scripts/tests/test_agent_console.py::test_bad_the_real_client_refuses_an_id_outside_the_list_and_falls_back \
  scripts/tests/test_agent_console.py::test_the_parser_never_names_an_option_the_table_does_not_hold \
  scripts/tests/test_agent_console.py::test_bad_an_unready_option_stays_listed_and_sends_nothing \
  scripts/tests/test_agent_console.py::test_bad_none_sends_nothing_and_prints_the_body_fact \
  scripts/tests/test_agent_console.py::test_bad_none_with_no_keyword_prints_every_missing_fact \
  2>&1 | grep -E 'PASSED|FAILED|ERROR|passed|failed' | sed 's/^.*::/  /' | cut -c1-160
named=${PIPESTATUS[0]}
run "$PY" -m pytest -q -p no:cacheprovider \
  hive_agent/test/test_seek.py hive_agent/test/test_camera_pose.py hive_agent/test/test_pickplace.py \
  hive_agent/test/test_skills.py hive_agent/test/test_fleet_report.py hive_agent/test/test_teach_cli.py \
  hive_agent/test/test_teach_model.py hive_agent/test/test_teach_store.py hive_agent/test/test_llm_client.py \
  scripts/tests/test_agent_console.py scripts/tests/test_camera_home.py scripts/tests/test_a13_checks.py \
  scripts/tests/test_operator_tools.py scripts/tests/test_timeouts_check.py scripts/tests/test_skill_goal.py \
  2>&1 | tail -3
whole=${PIPESTATUS[0]}
[ "$named" -eq 0 ] && [ "$whole" -eq 0 ] && pass a || fail a "unit tests (named $named, whole $whole)"

# ===== b. the pilot thresholds
say "===== b. the pilot thresholds, committed to DECISIONS.md before the gated runs"
git show HEAD:DECISIONS.md >"$OUT/decisions_head.md"
echo "\$ git log -1 -S'A13: pilot thresholds' -- DECISIONS.md"
git log -1 --format='  committed in %h %cI "%s"' -S'A13: pilot thresholds' -- DECISIONS.md
grep -n 'A13: pilot thresholds' "$OUT/decisions_head.md" | cut -c1-240
sed 's/search centring tolerance 4\.0 deg/search centring tolerance 6.0 deg/' "$OUT/decisions_head.md" >"$OUT/decisions_bad.md"
ok=1
cmp -s "$OUT/decisions_head.md" "$OUT/decisions_bad.md" && { say "the bad copy equals HEAD's: no 4.0 deg line"; ok=0; }
expect_refused "a DECISIONS.md that commits 6.0 deg" "DECISIONS.md commits 6 deg" judge thresholds "$OUT/decisions_bad.md" || ok=0
judge thresholds "$OUT/decisions_head.md" || ok=0
[ "$ok" -eq 1 ] && pass b || fail b "the thresholds"

# ===== setup: the fleet, then the in-run teach
say "===== setup. the fleet with an empty agent LLM key (the console reads its own; the instance makes no LLM call)"
run env HIVE_AGENT_LLM_API_KEY= bash "$HERE/fleet_up.sh" --conformance --robot "$CAMERA" | tail -4
[ "${PIPESTATUS[0]}" -eq 0 ] || abort "the fleet did not come up"
sleep 3
say "the approach stop: $OID with its near face ${STANDOFF} m ahead of the car's front, centred"
at_start || abort "the car is not on its start mark"
emu remove-block "$OID"
emu place-block "$(block_json "$OID" "$LABEL" red "${STOP_XY[@]}")"
emu place-block "$(block_json red_block_2 "$LABEL" red "${SECOND_XY[@]}")"
geo
expect_refused "teach approach with two blobs in view" "2 blobs in the frame" teach approach "$CAMERA" --standoff-m "$STANDOFF" \
  || abort "teach approach took a frame with two blobs"
emu remove-block red_block_2
teach approach "$CAMERA" --standoff-m "$STANDOFF" || abort "teach approach"
say "the camera's areas at the start mark (scene reset: $OID on its start spot)"
at_start || abort "the car is not on its start mark"
teach area "$CAMERA" work_area --polygon "$WORK_POLY" || abort "teach area work_area"
teach area "$CAMERA" pickup_zone --polygon "$PICKUP_POLY" || abort "teach area pickup_zone"
git diff --stat -- "$ARENA" | tail -1
pass setup

# ===== c. search_object
say "===== c. search_object vs emulator truth"
ok=1
say "c1: $OID 0.45 m straight behind the car"
at_start || ok=0
emu remove-block "$OID"
emu place-block "$(block_json "$OID" "$LABEL" red "${BEHIND_XY[@]}")"
geo
if goal c_search search_object "{\"label\": \"$LABEL\"}" "$SEARCH_TIMEOUT"; then
  mutate "$OUT/c_search.json" "$OUT/c_search_bad.json" "doc['end']['bearing_deg'] = 12.0" || ok=0
  expect_refused "a search that ended with the block 12 deg off the camera axis" "the truth bearing of the block is .* outside" judge search "$OUT/c_search_bad.json" || ok=0
  judge search "$OUT/c_search.json" || ok=0
else
  ok=0; say "c1: no run record"
fi
say "c2: only a green block in the field ($OID removed, green_block_1 on its spot)"
at_start || ok=0
emu remove-block "$OID"
emu place-block "$(block_json green_block_1 green_block green "${GREEN_XY[@]}")"
if goal c_absent search_object "{\"label\": \"$LABEL\"}" "$SEARCH_TIMEOUT"; then
  mutate "$OUT/c_absent.json" "$OUT/c_absent_bad1.json" "doc['cmds'].append({'ts': doc['cmds'][-1]['ts'], 'v': 0.15, 'w': 0.0})" || ok=0
  expect_refused "a sweep with one forward /cmd_vel" "with a forward move" judge absent "$OUT/c_absent_bad1.json" || ok=0
  mutate "$OUT/c_absent.json" "$OUT/c_absent_bad2.json" "doc['samples'] = doc['samples'][:len(doc['samples']) // 3]" || ok=0
  expect_refused "a sweep that turned a third as far" "bearings were never in an image" judge absent "$OUT/c_absent_bad2.json" || ok=0
  judge absent "$OUT/c_absent.json" || ok=0
else
  ok=0; say "c2: no run record"
fi
[ "$ok" -eq 1 ] && pass c || fail c "search"

# ===== e (with g). the camera pose epoch and camera-home
say "===== e. camera home: inspect_area after c's searches (the car where c2 left it), then camera-home"
ok=1
INSPECT="{\"area_id\": \"work_area\", \"object_query\": {\"label\": \"$LABEL\"}}"
if goal e_inspect_moved inspect_area "$INSPECT" "$INSPECT_TIMEOUT"; then
  mutate "$OUT/e_inspect_moved.json" "$OUT/e_inspect_moved_bad.json" \
    "doc['outcome'] = {'status': 'succeeded', 'result': {'found': False}}" || ok=0
  expect_refused "an inspect_area that ran across the epoch" "not refused camera_moved" judge inspect --code camera_moved "$OUT/e_inspect_moved_bad.json" || ok=0
  judge inspect --code camera_moved "$OUT/e_inspect_moved.json" || ok=0
else
  ok=0; say "e: no run record"
fi

say "===== g. Hive's fleet_report.py on $CAMERA's live report (the camera has moved)"
echo "\$ (cd $HIVE_REPO && git rev-parse --short HEAD): $(git -C "$HIVE_REPO" rev-parse --short HEAD)"
say "the report judge's bad cases (a kept new skill, a dropped or ready inspect_area / capture_image): scripts/tests/test_a13_checks.py, item a"
if run env ROS_DOMAIN_ID="$HIVE_DOMAIN" HIVE="$HIVE_REPO" "$PY" "$HERE/a13_checks.py" judge report "$CAMERA"; then
  pass g
else
  fail g "Hive's reading of the report"
fi

say "e: the car 0.10 m beside its mark (scene reset)"
emu reset
pose "${OFF_MARK[@]}" || ok=0
expect_refused "camera-home 0.10 m off the mark" "camera-home: REFUSED: offset" home e_home_off || ok=0
home_doc e_home_off REFUSED || ok=0
if goal e_inspect_off inspect_area "$INSPECT" "$INSPECT_TIMEOUT"; then
  judge inspect --code camera_moved "$OUT/e_inspect_off.json" || ok=0
else
  ok=0
fi
say "e: back on the start mark"
pose "${START[@]}" || ok=0
home e_home || ok=0
home_doc e_home PASS || ok=0
FOUND="$("$PY" "$HERE/a13_checks.py" zone "$LABEL" work_area)"
say "truth: a free $LABEL inside work_area's rect: $FOUND"
if goal e_inspect_home inspect_area "$INSPECT" "$INSPECT_TIMEOUT"; then
  mutate "$OUT/e_inspect_home.json" "$OUT/e_inspect_home_bad.json" \
    "doc['outcome'].setdefault('result', {})['found'] = not (doc['outcome'].get('result') or {}).get('found')" || ok=0
  expect_refused "an inspect_area whose found contradicts the truth" "the truth says" judge inspect --expect-found "$FOUND" "$OUT/e_inspect_home_bad.json" || ok=0
  judge inspect --expect-found "$FOUND" "$OUT/e_inspect_home.json" || ok=0
else
  ok=0
fi
[ "$ok" -eq 1 ] && pass e || fail e "camera home"

# ===== d. approach_object
say "===== d. approach_object vs emulator truth (taught standoff $STANDOFF m)"
ok=1; n=0
for spec in "${APPROACHES[@]}"; do
  n=$((n + 1))
  read -r ax ay aoff <<<"$spec"
  say "d$n: from ($ax, $ay), turned $aoff deg left of facing $OID"
  emu reset
  pose_at "$ax" "$ay" "$aoff" || { ok=0; continue; }
  geo
  if goal "d_approach$n" approach_object "{\"label\": \"$LABEL\"}" "$APPROACH_TIMEOUT"; then
    if [ "$n" -eq 1 ]; then
      mutate "$OUT/d_approach1.json" "$OUT/d_approach1_bad.json" "doc['end']['front_gap_m'] += 0.10" || ok=0
      expect_refused "an approach that stopped 0.10 m further out" "from the standoff" \
        judge approach --standoff "$STANDOFF" "$OUT/d_approach1_bad.json" || ok=0
    fi
    judge approach --standoff "$STANDOFF" "$OUT/d_approach$n.json" || ok=0
  else
    ok=0; say "d$n: no run record"
  fi
done
say "d6: the block taken out of view (to $LOST_TO, behind the divider) once the car has moved $TRIGGER_M m"
at_start || ok=0
if goal d_lost approach_object "{\"label\": \"$LABEL\"}" "$APPROACH_TIMEOUT" --move-when-moved "$TRIGGER_M" --move-to "$LOST_TO"; then
  GUARD_LOG="$( . "$ROOT/runs/car_stack/current.env" && echo "$CAR_STACK_RUN_DIR" )/$CAMERA.guard.log"
  say "guard log: ${GUARD_LOG#"$ROOT"/}: $(grep -m1 -o 'deadman [0-9.]* s' "$GUARD_LOG")"
  mutate "$OUT/d_lost.json" "$OUT/d_lost_bad.json" "doc['trigger']['t_before'] -= 1.0" || ok=0
  expect_refused "a car at rest 1 s later than it was" "after the block left the view" judge lost --guard-log "$GUARD_LOG" "$OUT/d_lost_bad.json" || ok=0
  judge lost --guard-log "$GUARD_LOG" "$OUT/d_lost.json" || ok=0
else
  ok=0; say "d6: no run record"
fi
say "d7: two red blocks in view"
at_start || ok=0
emu place-block "$(block_json red_block_2 "$LABEL" red "${SECOND_XY[@]}")"
if goal d_ambiguous approach_object "{\"label\": \"$LABEL\"}" "$APPROACH_TIMEOUT"; then
  mutate "$OUT/d_ambiguous.json" "$OUT/d_ambiguous_bad.json" "doc['samples'][-1]['x'] += 0.05" || ok=0
  expect_refused "a car that ended 5 cm from where it began" "the car moved:" judge still --code ambiguous_object "$OUT/d_ambiguous_bad.json" || ok=0
  judge still --code ambiguous_object "$OUT/d_ambiguous.json" || ok=0
else
  ok=0; say "d7: no run record"
fi
say "d8: a cancel once the car has moved $TRIGGER_M m"
at_start || ok=0
rm -f "$OUT/d_cancel.flag"
if goal d_cancel approach_object "{\"label\": \"$LABEL\"}" "$APPROACH_TIMEOUT" --cancel-file "$OUT/d_cancel.flag" --cancel-when-moved "$TRIGGER_M"; then
  mutate "$OUT/d_cancel.json" "$OUT/d_cancel_bad.json" "doc['trigger']['t_before'] -= 1.0" || ok=0
  expect_refused "a car at rest 1 s later than it was" "after the cancel" judge canceled "$OUT/d_cancel_bad.json" || ok=0
  judge canceled "$OUT/d_cancel.json" || ok=0
else
  ok=0; say "d8: no run record"
fi
[ "$ok" -eq 1 ] && pass d || fail d "approach"

# ===== f. the console
say "===== f. the operator console, the deterministic parser (--no-llm)"
ok=1
at_start || ok=0
printf '%s\n' "find the red box" "drive up to it" "is there a red block in the work area" >"$OUT/f1_requests.txt"
cat >"$OUT/f1_expect.json" <<'EOF'
[{"option": "search_red_block", "status": "succeeded", "found": true},
 {"option": "approach_red_block", "status": "succeeded"},
 {"option": "inspect_work_area_red_block", "note": "not ready: camera_moved"}]
EOF
console f1 "$OUT/f1_requests.txt" --no-llm || ok=0
if [ -s "$OUT/f1.jsonl" ]; then
  mutate_turns "$OUT/f1.jsonl" "$OUT/f1_bad.jsonl" "turns[0]['option'] = 'not_an_option'; turns[0]['choice'] = {'option_id': 'not_an_option'}" || ok=0
  expect_refused "a turn whose option is not in its list" "is not in its option list" judge console "$OUT/f1_bad.jsonl" || ok=0
  judge console --expect "$OUT/f1_expect.json" "$OUT/f1.jsonl" || ok=0
else
  ok=0
fi
say "f: the car back on its mark, camera-home"
pose "${START[@]}" || ok=0
home f_home || ok=0
FOUND="$("$PY" "$HERE/a13_checks.py" zone "$LABEL" work_area)"
say "truth: a free $LABEL inside work_area's rect: $FOUND"
printf '%s\n' "is there a red block in the work area" "take a picture of the work area" "pick up the red box" \
  "go to the drop-off zone" "map the arena" >"$OUT/f2_requests.txt"
cat >"$OUT/f2_expect.json" <<EOF
[{"option": "inspect_work_area_red_block", "status": "succeeded", "found": $FOUND},
 {"option": "capture_work_area", "status": "succeeded"},
 {"option": "none", "fact": "no gripper"},
 {"option": "none", "fact": "no pose (localization none)"},
 {"option": "none", "fact": "no lidar"}]
EOF
console f2 "$OUT/f2_requests.txt" --no-llm || ok=0
if [ -s "$OUT/f2.jsonl" ]; then
  mutate_turns "$OUT/f2.jsonl" "$OUT/f2_bad.jsonl" \
    "turns[2]['sent'] = True; turns[2]['steps'] = [{'skill': 'capture_image', 'params': {'area_id': 'work_area'}, 'outcome': {'status': 'succeeded'}}]" || ok=0
  expect_refused "a none that sent a goal" "option none sent" judge console "$OUT/f2_bad.jsonl" || ok=0
  judge console --expect "$OUT/f2_expect.json" "$OUT/f2.jsonl" || ok=0
else
  ok=0
fi
MODEL="$(llm_model)"
if [ -n "$MODEL" ]; then
  say "f: the LLM session ($MODEL; the key is read by the console, never printed): the same seven requests plus five free ones"
  emu reset
  pose "${START[@]}" || ok=0
  home f_home_llm || ok=0
  printf '%s\n' "find the red box" "drive up to it" "is there a red block in the work area" \
    "take a picture of the work area" "pick up the red box" "go to the drop-off zone" "map the arena" \
    "turn around until you see the green cube" "how many red blocks are in the pickup zone" \
    "get a photo of the pickup zone" "come closer to the red block" "bring me the blue block" >"$OUT/f3_requests.txt"
  # Groq's on-demand tier caps the model at 8000 tokens a minute and a turn costs about 1.1k: run 2 sent its none and
  # not-ready turns back to back, hit HTTP 429 and five of twelve choices fell back to the parser (KNOWN_FLAKES.md)
  PACE_S=20 console f3 "$OUT/f3_requests.txt" || ok=0
  if [ -s "$OUT/f3.jsonl" ]; then
    judge console "$OUT/f3.jsonl" || ok=0
    "$PY" - "$OUT/f3.jsonl" <<'EOF'
import json, sys
turns = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
sources = [t.get("source") for t in turns]
print(f"f3: {len(turns)} turns, choice sources {dict((s, sources.count(s)) for s in set(sources))}")
EOF
  else
    ok=0
  fi
else
  say "f: no LLM configured (HIVE_AGENT_LLM_BASE_URL / _MODEL unset): the LLM session is not run"
fi
[ "$ok" -eq 1 ] && pass f || fail f "the console"

# ===== h. regressions
say "===== h. regressions"
ok=1
run "$PY" -m pytest -q -p no:cacheprovider \
  hive_agent/test/test_pickplace.py hive_agent/test/test_pickplace_steps.py hive_agent/test/test_floor.py \
  hive_agent/test/test_peer_session.py scripts/tests/test_a11_checks.py scripts/tests/test_a11_probe.py \
  scripts/tests/test_a11_image_pairs.py 2>&1 | tail -2
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "h: A11's pick/place tests failed"; }
run bash "$HERE/check_isolation.sh" 2>&1 | tail -6
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "h: check_isolation.sh failed"; }
echo "\$ git grep -nE '<the three car ids>' -- hive_agent/hive_agent"
git grep -nE "$RULE7" -- hive_agent/hive_agent
rc=$?
say "rule-7 grep exit $rc (1: no match)"
[ "$rc" -eq 1 ] || ok=0
say "stopping the fleet and restoring $ARENA before a2_selfcheck.sh (it needs a clean tree)"
run bash "$HERE/fleet_down.sh" | tail -1
git diff --quiet -- "$ARENA" || { git checkout -- "$ARENA" && say "restored $ARENA (the teach of this run)"; }
run bash "$HERE/a2_selfcheck.sh" >"$OUT/a2.log" 2>&1
a2=$?
grep -E 'ITEM|SELF-CHECK|raw output' "$OUT/a2.log" | tail -12
[ "$a2" -eq 0 ] && grep -q 'A2 SELF-CHECK: PASS' "$OUT/a2.log" || { ok=0; say "h: a2_selfcheck.sh exit $a2"; }
say "the full suite (ROS and the install sourced)"
run "$PY" -m pytest -q -p no:cacheprovider 2>&1 | tail -4
[ "${PIPESTATUS[0]}" -eq 0 ] || { ok=0; say "h: the full suite failed"; }
[ "$ok" -eq 1 ] && pass h || fail h "regressions"

verdict
