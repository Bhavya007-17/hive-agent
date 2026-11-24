#!/usr/bin/env bash
# The Phase A5 laptop self-check, items a to d, every judge first on a deliberately bad case.
# sim_amr_01 is a SIM robot (synapse_sim's AMR in Gazebo, headless: not hardware); camera_01, lidar_01 and gripper_01  (isolation-ok: the A5 gate names the emulated laptop fleet)
# are emulated cars (not hardware). Starts and stops the simulation and the fleet itself; needs a clean tree, the
# sim_amr_01 index (scripts/hive-agent index sim_amr_01) and its route and area taught (hive-agent teach).
#
#   scripts/a5_selfcheck.sh
#
# pre the unit tests of the A5 code (extractors, repo path, sim fleet entries, skill_goal, these judges)
# a   the diff since the phase start: every path changed after the generality fix commit stays in robots/,
#     fleet.*.yaml, agenticros/configs/, arena/, knowledge/, docs/, scripts/ (and the two logs the phase orders
#     written, DECISIONS.md and KNOWN_FLAKES.md); the fix commit (hive_agent/hive_agent, approved after the stop)
#     shown on its own; no robot id and no emulator import in hive_agent/hive_agent
# b   body_lint rejects three wrong copies of robots/sim_amr_01.yaml, then passes the real one; describe of
#     sim_amr_01 from its running instance
# c   SIM: scan_route clear, blocked with a box spawned in the corridor, clear again; capture_image and its PNG;
#     then check_real.mjs 8/8 three times, sim_amr_01 in the camera, lidar and gripper role in turn
# d   docs/ADD_A_ROBOT.md
#
# Raw output: runs/selfcheck/a5/<timestamp>/selfcheck.log. Last line: A5 SELF-CHECK: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/runs/selfcheck/a5/$(date -u +%Y%m%dT%H%M%S)"
PHASE_START=4316f2c
FIX=fb738d9
ROBOT=sim_amr_01
SIM_LAUNCH=(synapse_sim sim_amr.launch.py gui:=false)
WORLD=synapse_indoor
mkdir -p "$OUT"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
cd "$ROOT" || exit 1
say() { echo "[a5] $*"; }
run() { echo "\$ $*"; "$@"; }
declare -A VERDICT
pass() { VERDICT[$1]=PASS; say "ITEM $1: PASS"; }
fail() { VERDICT[$1]=FAIL; say "ITEM $1: FAIL - $2"; }
expect_fail() {  # name, command...: the bad case must be refused
  local name="$1"; shift
  echo "\$ $* (bad case)"
  if "$@"; then say "BAD CASE NOT REFUSED: $name"; return 1; fi
  say "bad case refused as it must be: $name"; return 0
}
cleanup() { bash "$HERE/fleet_down.sh" >/dev/null 2>&1; bash "$HERE/sim_down.sh" >/dev/null 2>&1; }
trap cleanup EXIT

export HIVE_FLEET=laptop
say "profile: $("$PY" "$HERE/fleet.py" profile)   commit: $(git rev-parse --short HEAD)   $(date -u +%FT%TZ)"
say "SIM robot $ROBOT (Gazebo, not hardware); emulated cars camera_01 lidar_01 gripper_01 (not hardware)"  # isolation-ok: the A5 gate names the emulated laptop fleet
dirty="$(git status --porcelain --untracked-files=no)"
[ -z "$dirty" ] || { say "the tree is not clean:"; echo "$dirty"; say "commit or stash first"; echo "A5 SELF-CHECK: FAIL"; exit 1; }
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
set +u; source "$HOME/hive_ws/install/setup.bash"; set -u
command -v node >/dev/null 2>&1 || { [ -s "$HOME/.nvm/nvm.sh" ] && source "$HOME/.nvm/nvm.sh" >/dev/null; }

# ===== pre. unit tests
say "===== pre. unit tests of the A5 code"
if run "$PY" -m pytest -q -p no:cacheprovider hive_agent/test/test_knowledge_extract.py \
     hive_agent/test/test_knowledge_index.py scripts/tests/test_fleet.py scripts/tests/test_skill_goal.py \
     scripts/tests/test_a5_checks.py scripts/tests/test_body_lint.py; then pass pre; else fail pre "unit tests"; fi

# ===== a. the diff
say "===== a. git diff --stat since the phase start ($PHASE_START)"
run git log --oneline "$PHASE_START..HEAD"
run git diff --stat "$PHASE_START..HEAD"
say "the generality fix, its own commit (approved after the stop; the only change under hive_agent/):"
run git show --stat --format='%h %s' "$FIX"
git diff --name-only "$FIX..HEAD" >"$OUT/paths_after_fix.txt"
ok=1
printf 'robots/sim_amr_01.yaml\nhive_agent/hive_agent/skills/base.py\nCLAUDE.md\n' >"$OUT/paths_bad.txt"
expect_fail "a core path and a root file among the changed paths" "$PY" "$HERE/a5_checks.py" paths "$OUT/paths_bad.txt" || ok=0
echo "\$ git diff --name-only $FIX..HEAD | a5_checks.py paths"; "$PY" "$HERE/a5_checks.py" paths "$OUT/paths_after_fix.txt" || ok=0
[ "$(git rev-parse --short "$FIX^")" = "$(git rev-parse --short "$PHASE_START")" ] \
  || { say "the fix commit is not the first commit of the phase"; ok=0; }
pattern="camera_01|lidar_01|gripper_01|$ROBOT"  # isolation-ok: the A5 gate names the emulated laptop fleet
echo "\$ git grep -nE \"$pattern\" -- scripts/ (positive control: the grep finds the names where they are)"
found="$(git grep -nE "$pattern" -- scripts/)"   # no pipe to head: under pipefail its SIGPIPE fails the test
if [ -n "$found" ]; then say "$(wc -l <<<"$found") lines, e.g. $(head -n 1 <<<"$found")"; else say "the positive control found nothing"; ok=0; fi
echo "\$ git grep -nE \"$pattern\" -- hive_agent/hive_agent"
if git grep -nE "$pattern" -- hive_agent/hive_agent; then say "robot ids in the core"; ok=0; else say "(empty)"; fi
echo "\$ git grep -n hive_car_emulator -- hive_agent/hive_agent"
if git grep -n hive_car_emulator -- hive_agent/hive_agent; then say "the core names the emulator"; ok=0; else say "(empty)"; fi
[ "$ok" -eq 1 ] && pass a || fail a "a path, the grep or the commit order"

# ===== b. lint, then describe
say "===== b. body_lint on wrong copies of robots/$ROBOT.yaml, then the real one; describe $ROBOT"
ok=1
run "$PY" "$HERE/a5_checks.py" mutants "$ROOT" "$ROBOT" || ok=0
say "starting the simulation and the fleet"
run bash "$HERE/sim_up.sh" "$ROBOT" "${SIM_LAUNCH[@]}" | tail -6
[ "${PIPESTATUS[0]}" -eq 0 ] || { fail b "sim_up.sh"; ok=0; }
run bash "$HERE/fleet_up.sh" | tail -4
[ "${PIPESTATUS[0]}" -eq 0 ] || { fail b "fleet_up.sh"; ok=0; }
ROS_DOMAIN_ID=77 python3 "$HERE/fleet_probe.py" describe "$ROBOT" >"$OUT/describe.json" 2>&1 || ok=0
echo "\$ python3 scripts/fleet_probe.py describe $ROBOT"; cat "$OUT/describe.json"
"$PY" - "$OUT/describe.json" "$OUT/describe_bad.json" <<'EOF'
import json, sys
doc = json.load(open(sys.argv[1]))
doc["health"]["problems"] = ["lidar: no message within the freshness bound"]
json.dump(doc, open(sys.argv[2], "w"))
EOF
expect_fail "a describe with a health problem" "$PY" "$HERE/a5_checks.py" describe "$OUT/describe_bad.json" "$ROBOT" || ok=0
run "$PY" "$HERE/a5_checks.py" describe "$OUT/describe.json" "$ROBOT" || ok=0
[ "$ok" -eq 1 ] && pass b || fail b "lint mutants or describe"

# ===== c. SIM skills, then check_real
say "===== c. SIM skills through a direct action client, then check_real 8/8 x 3"
ok=1
goal() {  # name, skill, params
  echo "\$ python3 scripts/skill_goal.py $ROBOT $2 '$3'"
  ROS_DOMAIN_ID=77 "$PY" "$HERE/skill_goal.py" "$ROBOT" "$2" "$3" --out "$OUT/$1.json" | tail -40
}
gz_world() {  # create | remove, request
  GZ_IP=127.0.0.1 GZ_PARTITION="$ROBOT" timeout 20 gz service -s "/world/$WORLD/$1" --reqtype "$2" \
    --reptype gz.msgs.Boolean --timeout 5000 --req "$3"
}
goal scan_clear scan_route '{"route_id": "pickup_corridor"}'
expect_fail "the clear scan judged as blocked" "$PY" "$HERE/a5_checks.py" outcome "$OUT/scan_clear.json" \
  status=succeeded result.status=blocked || ok=0
run "$PY" "$HERE/a5_checks.py" outcome "$OUT/scan_clear.json" status=succeeded result.status=clear \
  observations.0.kind=route_clear || ok=0
say "test script only (sim world truth, never an agent input): a 0.3 x 0.6 x 0.5 m box at x 1.2 m, in the corridor"
box="<?xml version='1.0'?><sdf version='1.9'><model name='a5_block'><static>true</static><link name='l'><collision name='c'><geometry><box><size>0.3 0.6 0.5</size></box></geometry></collision><visual name='v'><geometry><box><size>0.3 0.6 0.5</size></box></geometry></visual></link></model></sdf>"
run gz_world create gz.msgs.EntityFactory "sdf: \"$box\" pose: {position: {x: 1.2, y: 0.0, z: 0.25}}" || ok=0
sleep 3
goal scan_blocked scan_route '{"route_id": "pickup_corridor"}'
expect_fail "the blocked scan judged as clear" "$PY" "$HERE/a5_checks.py" outcome "$OUT/scan_blocked.json" \
  status=succeeded result.status=clear || ok=0
run "$PY" "$HERE/a5_checks.py" outcome "$OUT/scan_blocked.json" status=succeeded result.status=blocked \
  observations.0.kind=route_blocked || ok=0
run gz_world remove gz.msgs.Entity 'name: "a5_block" type: MODEL' || ok=0
sleep 3
goal scan_clear_again scan_route '{"route_id": "pickup_corridor"}'
run "$PY" "$HERE/a5_checks.py" outcome "$OUT/scan_clear_again.json" status=succeeded result.status=clear || ok=0
goal capture capture_image '{"area_id": "work_area"}'
expect_fail "the capture judged as failed" "$PY" "$HERE/a5_checks.py" outcome "$OUT/capture.json" status=failed || ok=0
run "$PY" "$HERE/a5_checks.py" outcome "$OUT/capture.json" status=succeeded observations.0.kind=image || ok=0
"$PY" - "$OUT/capture.json" <<'EOF' || ok=0
import json, struct, sys
ref = json.load(open(sys.argv[1]))["result"]["image_ref"]
data = open(ref.removeprefix("file://"), "rb").read()
w, h = struct.unpack(">II", data[16:24])
print(f"SIM image {ref}: {len(data)} bytes, PNG {w}x{h}")
sys.exit(0 if data[:8] == b"\x89PNG\r\n\x1a\n" and (w, h) == (640, 480) else 1)
EOF
say "restarting the fleet with --conformance for check_real"
run bash "$HERE/fleet_down.sh" | tail -1
run bash "$HERE/fleet_up.sh" --conformance | tail -2
[ "${PIPESTATUS[0]}" -eq 0 ] || ok=0
printf 'PASS  success\nFAIL  cancel isolation: concurrent goal on another robot unaffected\n7/8 checks passed\n' >"$OUT/check_real_bad.txt"
expect_fail "a check_real run with one FAIL" "$PY" "$HERE/a5_checks.py" check-real "$OUT/check_real_bad.txt" || ok=0
for roles in "$ROBOT,lidar_01,gripper_01" "camera_01,$ROBOT,gripper_01" "camera_01,lidar_01,$ROBOT"; do  # isolation-ok: the A5 gate names the emulated laptop fleet
  echo "\$ CHECK_ROBOTS=$roles node scripts/check_real.mjs --via core"
  CHECK_ROBOTS="$roles" timeout 300 node "$HERE/check_real.mjs" --via core >"$OUT/check_real_${roles//,/_}.txt" 2>&1
  grep -E '^(PASS|FAIL)|checks passed' "$OUT/check_real_${roles//,/_}.txt"
  "$PY" "$HERE/a5_checks.py" check-real "$OUT/check_real_${roles//,/_}.txt" || ok=0
done
[ "$ok" -eq 1 ] && pass c || fail c "a SIM skill outcome or a check_real run"

# ===== d. the doc
say "===== d. docs/ADD_A_ROBOT.md"
if [ -s docs/ADD_A_ROBOT.md ]; then run cat docs/ADD_A_ROBOT.md; pass d; else fail d "docs/ADD_A_ROBOT.md is missing"; fi

say "stopping the fleet and the simulation"
run bash "$HERE/fleet_down.sh" | tail -1
run bash "$HERE/sim_down.sh" | tail -1
all=PASS
for item in pre a b c d; do
  say "$item: ${VERDICT[$item]:-FAIL}"
  [ "${VERDICT[$item]:-FAIL}" = PASS ] || all=FAIL
done
say "raw output: $OUT/selfcheck.log"
echo "A5 SELF-CHECK: $all"
[ "$all" = PASS ]
