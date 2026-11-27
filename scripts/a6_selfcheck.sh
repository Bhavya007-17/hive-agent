#!/usr/bin/env bash
# The Phase A6 laptop self-check, items a to f, every judge first on a deliberately bad case.
# lidar_01 is an emulated car (not hardware). Starts and stops the fleet and lidar_01's nav stack itself; needs a  (isolation-ok: the A6 gate runs on emulated lidar_01)
# clean tree (tracked files). SLAM starts on the start mark at every run, so the places are taught inside the run
# (the localization epoch is per session): a test-harness Nav2 goal puts the car there (scripts/a6_probe.py goto),
# then `hive-agent teach place`. arena/arena.laptop.yaml is restored on exit.
#
#   scripts/a6_selfcheck.sh
#
# pre the unit tests of the A6 code (nav core, navigate_to, teach, pose publisher, the probe, skill_goal, the judges)
# a   TF per link (rate, static or not), the /odom and /map rates, the map -> laser chain
# b   the timed_move loop through the guard: SLAM's map pose vs truth at every stop and at the end (loop closure);
#     the map PNG with the trajectory
# c   ros2 topic info -v /cmd_vel raw, then the graph: the guard is the only /cmd_vel publisher, Nav2 feeds it
# d   navigate_to 3/3 (far, near, far) through the instance, the truth vs the place and vs the taught truth
# e   navigate_to canceled mid-route: the guard_state trace, canceled {effect_committed: false}, truth at rest <= 1 s
# f   a goal outside workspaceLimits refused by AgenticROS before Nav2 saw it (a goal inside first: the control)
#
# Truth is emulator truth read by this test script (scripts/emu_ctl.py), never an agent input.
# Raw output: runs/selfcheck/a6/<timestamp>/selfcheck.log. Last line: A6 SELF-CHECK: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/runs/selfcheck/a6/$(date -u +%Y%m%dT%H%M%S)"
CAR=lidar_01  # isolation-ok: the A6 gate runs on emulated lidar_01
HIVE_DOMAIN=77
ARENA=arena/arena.laptop.yaml
FAR=pickup_zone; FAR_POSE=(3.4 2.2 1.5708)   # the end of the pickup_corridor route, facing the block
NEAR=lidar_post; NEAR_POSE=(0.6 1.5 3.1416)  # by the start mark, facing back the way it came
CANCEL_AFTER_S=6
mkdir -p "$OUT"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
cd "$ROOT" || exit 1
say() { echo "[a6] $*"; }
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
cleanup() {
  bash "$HERE/nav_down.sh" >/dev/null 2>&1
  bash "$HERE/fleet_down.sh" >/dev/null 2>&1
  git diff --quiet -- "$ARENA" || { git checkout -- "$ARENA" && say "restored $ARENA (the places taught in this run)"; }
}
trap cleanup EXIT
verdict() {
  local all=PASS item
  for item in pre a b c d e f; do
    say "$item: ${VERDICT[$item]:-FAIL}"
    [ "${VERDICT[$item]:-FAIL}" = PASS ] || all=FAIL
  done
  say "raw output: $OUT/selfcheck.log"
  echo "A6 SELF-CHECK: $all"
  [ "$all" = PASS ]
}

export HIVE_FLEET=laptop
say "profile: $("$PY" "$HERE/fleet.py" profile)   commit: $(git rev-parse --short HEAD)   $(date -u +%FT%TZ)"
say "emulated cars camera_01 lidar_01 gripper_01 (not hardware); the nav stack runs for $CAR"  # isolation-ok: the A6 gate runs on emulated lidar_01
dirty="$(git status --porcelain --untracked-files=no)"
[ -z "$dirty" ] || { say "the tree is not clean:"; echo "$dirty"; say "commit or stash first"; echo "A6 SELF-CHECK: FAIL"; exit 1; }
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
set +u; source "$HOME/hive_ws/install/setup.bash"; set -u
# node for the AgenticROS MCP server the fence probe starts (nvm, as scripts/pins.sh builds it)
command -v node >/dev/null 2>&1 || { [ -s "$HOME/.nvm/nvm.sh" ] && { set +u; source "$HOME/.nvm/nvm.sh" >/dev/null; set -u; }; }
# the car's ROS environment as env(1) arguments (scripts/ros_env.sh): this shell keeps its overlay
car_env="$(bash "$HERE/ros_env.sh" "$CAR" 2>/dev/null)" \
  || { say "no ROS environment for $CAR (scripts/ros_env.sh)"; echo "A6 SELF-CHECK: FAIL"; exit 1; }
mapfile -t CAR_ENV <<<"$car_env"
CAR_DOMAIN="$(sed -n 's/^ROS_DOMAIN_ID=//p' <<<"$car_env")"
[ -n "$CAR_DOMAIN" ] || { say "no ROS domain for $CAR in the fleet"; echo "A6 SELF-CHECK: FAIL"; exit 1; }
say "$CAR domain $CAR_DOMAIN, Hive domain $HIVE_DOMAIN"
oncar() { env "${CAR_ENV[@]}" "$@"; }
truth() {  # out file: the car's emulator truth now (a test-harness read)
  "$PY" - "$CAR" "$1" <<'EOF'
import json, sys
sys.path.insert(0, "scripts")
import a6_probe
doc = a6_probe.truth(sys.argv[1])
json.dump(doc, open(sys.argv[2], "w"))
print(f"truth {sys.argv[1]}: x {doc['x']:.3f} y {doc['y']:.3f} yaw {doc['yaw']:+.3f}")
EOF
}
mutate() {  # in, out, python expression on `doc`: a deliberately bad copy of an evidence file
  "$PY" - "$1" "$2" "$3" <<'EOF'
import json, sys
doc = json.load(open(sys.argv[1]))
exec(sys.argv[3])
json.dump(doc, open(sys.argv[2], "w"))
EOF
}

# the installed hive_agent comes first on PYTHONPATH and shadows the source: build it from this tree first
say "building the install from this tree"
echo "\$ bash scripts/build_ws.sh agent"
if ! env -u VIRTUAL_ENV bash "$HERE/build_ws.sh" agent >"$OUT/build.log" 2>&1; then
  tail -5 "$OUT/build.log"; say "the build failed"; echo "A6 SELF-CHECK: FAIL"; exit 1
fi
tail -1 "$OUT/build.log"

# ===== pre. unit tests
say "===== pre. unit tests of the A6 code"
if run "$PY" -m pytest -q -p no:cacheprovider hive_agent/test/test_nav_core.py hive_agent/test/test_navigate.py \
     hive_agent/test/test_teach_cli.py hive_agent/test/test_teach_model.py hive_agent/test/test_teach_store.py \
     hive_car_stack/test/test_pose_publisher.py scripts/tests/test_nav_params.py scripts/tests/test_a6_checks.py \
     scripts/tests/test_a6_probe.py scripts/tests/test_skill_goal.py scripts/tests/test_fleet_probe.py; then
  pass pre
else
  fail pre "unit tests"
fi

# the emulated cars only: sim_amr_01 (sim: true, the A5 Gazebo robot) needs scripts/sim_up.sh, which A6 does not
# start (Gazebo's CPU load next to the emulator); fleet_up.sh refuses a name the fleet file does not have
say "starting the fleet (camera_01 lidar_01 gripper_01; sim_amr_01 left out: it needs Gazebo, scripts/sim_up.sh)"  # isolation-ok: the A6 gate runs on emulated lidar_01
run bash "$HERE/fleet_up.sh" --robot camera_01 --robot "$CAR" --robot gripper_01 | tail -4  # isolation-ok: the A6 gate runs on emulated lidar_01
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  say "the fleet did not come up: items a to f cannot run"
  verdict; exit 1
fi
say "starting $CAR's nav stack on its start mark"
oncar bash "$HERE/nav_up.sh" "$CAR" | tail -4
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  say "the nav stack did not come up: items a to f cannot run"
  verdict; exit 1
fi

# ===== a. TF and rates
say "===== a. TF per link, /odom and /map rates"
ok=1
run oncar "$PY" "$HERE/a6_probe.py" tf --seconds 10 --out "$OUT/tf.json" || ok=0
mutate "$OUT/tf.json" "$OUT/tf_bad.json" \
  'doc["links"] = [k for k in doc["links"] if (k["parent"], k["child"]) != ("map", "odom")]'
expect_fail "a tree without map -> odom" "$PY" "$HERE/a6_checks.py" tf "$OUT/tf_bad.json" || ok=0
run "$PY" "$HERE/a6_checks.py" tf "$OUT/tf.json" || ok=0
[ "$ok" -eq 1 ] && pass a || fail a "the TF tree or a rate"

# ===== b. the loop and the map
say "===== b. timed_move loop through the guard; SLAM vs truth; the map"
ok=1
run oncar "$PY" "$HERE/a6_probe.py" loop --out "$OUT/loop.json" --png "$OUT/map.png" || ok=0
mutate "$OUT/loop.json" "$OUT/loop_bad.json" 'doc["samples"][-1]["truth"]["x"] += 0.3'
expect_fail "a loop whose end is 0.3 m off the truth" "$PY" "$HERE/a6_checks.py" loop "$OUT/loop_bad.json" || ok=0
run "$PY" "$HERE/a6_checks.py" loop "$OUT/loop.json" || ok=0
say "map PNG: $OUT/map.png"
[ "$ok" -eq 1 ] && pass b || fail b "the loop or the map"

# ===== c. one /cmd_vel writer
say "===== c. /cmd_vel: the guard only"
ok=1
echo "\$ ros2 topic info -v /cmd_vel --no-daemon (domain $CAR_DOMAIN)"
oncar timeout 25 ros2 topic info -v /cmd_vel --no-daemon || ok=0
echo "\$ python3 scripts/graph_probe.py $CAR_DOMAIN --wait 3"
oncar "$PY" "$HERE/graph_probe.py" "$CAR_DOMAIN" --wait 3 >"$OUT/graph.txt" || ok=0
grep -E '^(#|/cmd_vel |/hive/cmd_vel_nav )' "$OUT/graph.txt"
sed -E '/^\/cmd_vel /{s/pubs=1 /pubs=2 /;s/pub_nodes=([^ ]+)/pub_nodes=\1,\/controller_server/}' "$OUT/graph.txt" \
  >"$OUT/graph_bad.txt"
expect_fail "Nav2's controller also on /cmd_vel" "$PY" "$HERE/a6_checks.py" cmd-vel "$OUT/graph_bad.txt" || ok=0
run "$PY" "$HERE/a6_checks.py" cmd-vel "$OUT/graph.txt" || ok=0
[ "$ok" -eq 1 ] && pass c || fail c "a /cmd_vel publisher besides the guard"

# ===== teach the two places (test harness: a Nav2 goal puts the car there)
teach() {  # location, x, y, yaw
  run oncar "$PY" "$HERE/a6_probe.py" goto "$2" "$3" "$4" --out "$OUT/teach_goto_$1.json" || return 1
  run "$HERE/hive-agent" teach place "$CAR" "$1" || return 1
  truth "$OUT/teach_truth_$1.json"
}
say "===== teaching $FAR and $NEAR for this SLAM session"
taught=1
teach "$FAR" "${FAR_POSE[@]}" || taught=0
teach "$NEAR" "${NEAR_POSE[@]}" || taught=0
[ "$taught" -eq 1 ] || say "teaching failed: d and e cannot pass"

# ===== d. navigate_to 3/3
say "===== d. navigate_to 3/3 through the instance (far, near, far)"
ok=$taught
n=0
for loc in "$FAR" "$NEAR" "$FAR"; do
  n=$((n + 1))
  truth "$OUT/nav_${n}_before.json"
  echo "\$ python3 scripts/skill_goal.py $CAR navigate_to '{\"location_id\": \"$loc\", \"route_id\": null}' --timeout 120"
  ROS_DOMAIN_ID=$HIVE_DOMAIN "$PY" "$HERE/skill_goal.py" "$CAR" navigate_to \
    "{\"location_id\": \"$loc\", \"route_id\": null}" --timeout 120 --out "$OUT/nav_${n}.json" | tail -20
  truth "$OUT/nav_${n}_after.json"
done
"$PY" - "$OUT" "$CAR" "$ARENA" "$FAR" "$NEAR" "$FAR" <<'EOF' || ok=0
import json, sys, yaml
from pathlib import Path
out, car, arena, locs = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
places = (yaml.safe_load(open(arena)).get("teach") or {}).get("places") or {}
def load(name):
    p = out / name
    return json.loads(p.read_text()) if p.exists() else None
trials = [{"location_id": loc, "outcome": load(f"nav_{n}.json"),
           "place": ((places.get(loc) or {}).get(car) or {}).get("pose"),
           "teach_truth": load(f"teach_truth_{loc}.json"), "truth_before": load(f"nav_{n}_before.json"),
           "truth": load(f"nav_{n}_after.json")} for n, loc in enumerate(locs, 1)]
(out / "navigate.json").write_text(json.dumps(trials, indent=1))
EOF
mutate "$OUT/navigate.json" "$OUT/navigate_bad.json" 'doc[1]["truth"]["x"] += 0.3'
expect_fail "trial 2 stopping 0.3 m off" "$PY" "$HERE/a6_checks.py" navigate "$OUT/navigate_bad.json" || ok=0
run "$PY" "$HERE/a6_checks.py" navigate "$OUT/navigate.json" || ok=0
[ "$ok" -eq 1 ] && pass d || fail d "a navigate_to trial"

# ===== e. cancel mid-route
say "===== e. navigate_to $NEAR canceled ${CANCEL_AFTER_S} s after acceptance"
ok=$taught
oncar "$PY" "$HERE/a6_probe.py" watch --seconds 45 --out "$OUT/cancel_watch.jsonl" >"$OUT/cancel_watch.log" 2>&1 &
watch_pid=$!
sleep 2
echo "\$ python3 scripts/skill_goal.py $CAR navigate_to '{\"location_id\": \"$NEAR\", \"route_id\": null}' --timeout 120 --cancel-after $CANCEL_AFTER_S"
ROS_DOMAIN_ID=$HIVE_DOMAIN "$PY" "$HERE/skill_goal.py" "$CAR" navigate_to "{\"location_id\": \"$NEAR\", \"route_id\": null}" \
  --timeout 120 --cancel-after "$CANCEL_AFTER_S" --out "$OUT/cancel.json" | tail -20
wait "$watch_pid" || { say "the watch did not see guard, Nav2 and truth"; ok=0; }
say "guard_state trace (mode changes, seconds from the cancel):"
"$PY" - "$OUT/cancel.json" "$OUT/cancel_watch.jsonl" <<'EOF'
import json, sys
sent = ((json.load(open(sys.argv[1])).get("cancel") or {}).get("sent_ts")) or 0.0
last = None
for line in open(sys.argv[2]):
    e = json.loads(line)
    if e.get("src") == "guard" and e.get("mode") != last:
        print(f"  {e['ts'] - sent:+7.2f} s  mode {e.get('mode')}")
        last = e.get("mode")
EOF
mutate "$OUT/cancel.json" "$OUT/cancel_bad.json" 'doc["status"] = "succeeded"; doc["result"] = {"location_id": "x"}'
expect_fail "an outcome that was not canceled" "$PY" "$HERE/a6_checks.py" cancel "$OUT/cancel_bad.json" \
  "$OUT/cancel_watch.jsonl" || ok=0
run "$PY" "$HERE/a6_checks.py" cancel "$OUT/cancel.json" "$OUT/cancel_watch.jsonl" || ok=0
[ "$ok" -eq 1 ] && pass e || fail e "the cancel"

# ===== f. the fence
say "===== f. a goal outside workspaceLimits, refused before Nav2"
ok=1
oncar "$PY" "$HERE/a6_probe.py" watch --seconds 45 --out "$OUT/fence_watch.jsonl" >"$OUT/fence_watch.log" 2>&1 &
watch_pid=$!
sleep 2
run oncar "$PY" "$HERE/a6_probe.py" fence --out "$OUT/fence.json" || ok=0
wait "$watch_pid" || { say "the watch did not see guard, Nav2 and truth"; ok=0; }
mutate "$OUT/fence.json" "$OUT/fence_bad.json" 'doc["outside"]["status"] = "ok"; doc["outside"]["error"] = ""'
expect_fail "an outside goal that was not refused" "$PY" "$HERE/a6_checks.py" fence "$OUT/fence_bad.json" \
  "$OUT/fence_watch.jsonl" || ok=0
run "$PY" "$HERE/a6_checks.py" fence "$OUT/fence.json" "$OUT/fence_watch.jsonl" || ok=0
[ "$ok" -eq 1 ] && pass f || fail f "the fence"

say "stopping the nav stack and the fleet"
run bash "$HERE/nav_down.sh" | tail -1
run bash "$HERE/fleet_down.sh" | tail -1
verdict
