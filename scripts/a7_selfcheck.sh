#!/usr/bin/env bash
# The Phase A7 laptop self-check, items a to d, every judge first on a deliberately bad case.
# CAR (below) is an emulated car (not hardware). Starts and stops the fleet and CAR's nav stack itself, once per
# item b, c and d (fleet_down.sh stops the emulators, so every run starts on the start mark, where SLAM starts);
# needs a clean tree (tracked files).
#
#   scripts/a7_selfcheck.sh
#
# pre the unit tests of the A7 code (frontiers, candidates, grid, map_area, the LLM client, skill_goal, the judges)
# a   the candidate unit tests on saved grids (a planted pose outside the boundary minus the margin rejected), then
#     the candidates of the pilot start map re-checked on our own read of it (scripts/a7_checks.py candidates)
# b   map_area on the emulated CAR: the result, coverage over time, the free-space agreement with the emulator's
#     true arena, the step plan with every choice and its rationale (the LLM chooses)
# c   the same with HIVE_AGENT_LLM_API_KEY removed (empty in the instances' environment, which wins over .env): the
#     fallback completes and every drive plan shows planner template
# d   map_area canceled mid-run once the truth shows the car driving: canceled {effect_committed: false, map_ref},
#     the truth wheel speeds at rest, the partial map saved
#
# Truth is emulator truth read by this test script (scripts/emu_ctl.py), never an agent input; the cancel trigger of
# item d is a test harness reading it too. The LLM key is never printed.
# Raw output: runs/selfcheck/a7/<timestamp>/selfcheck.log. Last line: A7 SELF-CHECK: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/runs/selfcheck/a7/$(date -u +%Y%m%dT%H%M%S)"
CAR=lidar_01; OTHER_CARS=(camera_01 gripper_01)  # isolation-ok: the A7 phase maps with emulated lidar_01; the rest of the laptop fleet without sim_amr_01 (it needs Gazebo)
HIVE_DOMAIN=77
AREA='{"area_id": "arena"}'
MAP_TIMEOUT_S=400          # the envelope's timeout_s of a full map_area run
SETTLE_S=8                 # after nav_up: the instance's health poll sees the nav stack (2 s poll, KNOWN_FLAKES)
CANCEL_MIN_S=10            # item d cancels no earlier than this after the goal ...
CANCEL_DRIVING_S=1.0       # ... once the truth wheel speed has stayed above CANCEL_MPS this long
CANCEL_MPS=0.05
CANCEL_BUDGET_S=60
START_MAP=hive_agent/test/data/a7_maps/m0.pgm
mkdir -p "$OUT"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
cd "$ROOT" || exit 1
say() { echo "[a7] $*"; }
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
down() {
  bash "$HERE/nav_down.sh" >/dev/null 2>&1
  bash "$HERE/fleet_down.sh" >/dev/null 2>&1
}
trap down EXIT
verdict() {
  local all=PASS item
  for item in pre a b c d; do
    say "$item: ${VERDICT[$item]:-FAIL}"
    [ "${VERDICT[$item]:-FAIL}" = PASS ] || all=FAIL
  done
  say "raw output: $OUT/selfcheck.log"
  echo "A7 SELF-CHECK: $all"
  [ "$all" = PASS ]
}

export HIVE_FLEET=laptop
say "profile: $("$PY" "$HERE/fleet.py" profile)   commit: $(git rev-parse --short HEAD)   $(date -u +%FT%TZ)"
say "emulated cars $CAR ${OTHER_CARS[*]} (not hardware); the nav stack and map_area run on $CAR"
dirty="$(git status --porcelain --untracked-files=no)"
[ -z "$dirty" ] || { say "the tree is not clean:"; echo "$dirty"; say "commit or stash first"; echo "A7 SELF-CHECK: FAIL"; exit 1; }
# the pinned Hive checkout (A9); this self-check starts no Executive and no bridge, so no core is checked
echo "\$ python scripts/hive_pin_check.py --no-core"
"$PY" "$HERE/hive_pin_check.py" --no-core || { echo "A7 SELF-CHECK: FAIL"; exit 1; }
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
set +u; source "$HOME/hive_ws/install/setup.bash"; set -u
# node for the AgenticROS MCP server each instance spawns (nvm, as scripts/pins.sh builds it)
command -v node >/dev/null 2>&1 || { [ -s "$HOME/.nvm/nvm.sh" ] && { set +u; source "$HOME/.nvm/nvm.sh" >/dev/null; set -u; }; }
# the car's ROS environment as env(1) arguments (scripts/ros_env.sh): this shell keeps its overlay
car_env="$(bash "$HERE/ros_env.sh" "$CAR" 2>/dev/null)" \
  || { say "no ROS environment for $CAR (scripts/ros_env.sh)"; echo "A7 SELF-CHECK: FAIL"; exit 1; }
mapfile -t CAR_ENV <<<"$car_env"
CAR_DOMAIN="$(sed -n 's/^ROS_DOMAIN_ID=//p' <<<"$car_env")"
[ -n "$CAR_DOMAIN" ] || { say "no ROS domain for $CAR in the fleet"; echo "A7 SELF-CHECK: FAIL"; exit 1; }
say "$CAR domain $CAR_DOMAIN, Hive domain $HIVE_DOMAIN"
oncar() { env "${CAR_ENV[@]}" "$@"; }
mutate() {  # in, out, python expression on `doc`: a deliberately bad copy of a JSON evidence file
  "$PY" - "$1" "$2" "$3" <<'EOF'
import json, sys
doc = json.load(open(sys.argv[1]))
exec(sys.argv[3])
json.dump(doc, open(sys.argv[2], "w"))
EOF
}
mutate_log() {  # in, out, python expression on `events`: a deliberately bad copy of an attempt log
  "$PY" - "$1" "$2" "$3" <<'EOF'
import json, sys
events = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
exec(sys.argv[3])
open(sys.argv[2], "w").write("".join(json.dumps(e) + "\n" for e in events))
EOF
}
up() {  # [env assignments...]: the fleet (the emulated cars only) and the car's nav stack on its start mark
  local robots=() r
  for r in "$CAR" "${OTHER_CARS[@]}"; do robots+=(--robot "$r"); done
  say "starting the fleet ($CAR ${OTHER_CARS[*]}; the sim robot left out: it needs Gazebo) and $CAR's nav stack"
  echo "\$ $* bash scripts/fleet_up.sh ${robots[*]}"
  env "$@" bash "$HERE/fleet_up.sh" "${robots[@]}" | tail -3
  [ "${PIPESTATUS[0]}" -eq 0 ] || { say "the fleet did not come up"; return 1; }
  oncar bash "$HERE/nav_up.sh" "$CAR" | tail -3
  [ "${PIPESTATUS[0]}" -eq 0 ] || { say "the nav stack did not come up"; return 1; }
  sleep "$SETTLE_S"; say "settled $SETTLE_S s"
}
map_area() {  # name, extra skill_goal args...: one map_area goal; leaves $OUT/<name>.json, <name>_truth.json, LOG
  local name="$1"; shift
  echo "\$ python3 scripts/skill_goal.py $CAR map_area '$AREA' --timeout $MAP_TIMEOUT_S $*"
  ROS_DOMAIN_ID=$HIVE_DOMAIN "$PY" "$HERE/skill_goal.py" "$CAR" map_area "$AREA" --timeout "$MAP_TIMEOUT_S" \
    --out "$OUT/$name.json" "$@" >"$OUT/$name.txt" 2>&1
  grep -vE '^ ' "$OUT/$name.txt" | tail -25
  "$PY" "$HERE/emu_ctl.py" truth | tail -1 >"$OUT/${name}_truth.json"
  local run_id
  run_id="$(sed -n 's/^reset: run //p' "$OUT/$name.txt" | tail -1)"
  LOG="runs/$run_id/$run_id-a1.jsonl"
  say "$name: run $run_id, attempt log $LOG"
}

# the installed hive_agent comes first on PYTHONPATH and shadows the source: build it from this tree first
say "building the install from this tree"
echo "\$ bash scripts/build_ws.sh agent"
if ! env -u VIRTUAL_ENV bash "$HERE/build_ws.sh" agent >"$OUT/build.log" 2>&1; then
  tail -5 "$OUT/build.log"; say "the build failed"; echo "A7 SELF-CHECK: FAIL"; exit 1
fi
tail -1 "$OUT/build.log"

# ===== pre. unit tests
say "===== pre. unit tests of the A7 code"
if run "$PY" -m pytest -q -p no:cacheprovider hive_agent/test/test_mapping.py hive_agent/test/test_map_core.py \
     hive_agent/test/test_map_area.py hive_agent/test/test_llm_client.py hive_agent/test/test_skills.py \
     hive_agent/test/test_step_plan.py hive_agent/test/test_teach_model.py hive_agent/test/test_instance_ros.py \
     hive_agent/test/test_body_loader.py scripts/tests/test_body.py scripts/tests/test_car_params.py \
     scripts/tests/test_arena.py scripts/tests/test_skill_goal.py scripts/tests/test_a7_checks.py; then
  pass pre
else
  fail pre "unit tests"
fi

# ===== a. candidates on saved grids
say "===== a. candidate unit tests on saved grids; the start map's candidates re-checked"
ok=1
echo "\$ python -m pytest -v hive_agent/test/test_mapping.py"
"$PY" -m pytest -v -p no:cacheprovider hive_agent/test/test_mapping.py >"$OUT/a_tests.txt" 2>&1 || ok=0
grep -E 'PASSED|FAILED|ERROR|[0-9]+ (passed|failed)' "$OUT/a_tests.txt" | sed -E 's/ +\[ *[0-9]+%\]$//'
expect_fail "a made-up candidate at (4.3, 1.5), outside the arena minus the margin" \
  "$PY" "$HERE/a7_checks.py" candidates "$START_MAP" --robot "$CAR" --planted 4.3 1.5 --inject 4.3 1.5 || ok=0
run "$PY" "$HERE/a7_checks.py" candidates "$START_MAP" --robot "$CAR" --planted 4.3 1.5 --planted 3.9 1.5 || ok=0
[ "$ok" -eq 1 ] && pass a || fail a "a candidate test or the re-check"

# ===== b. map_area, the LLM chooses
say "===== b. map_area on $CAR (EMULATED), the LLM chooses among the validated candidates"
ok=1
if up; then
  map_area mapped
  mutate "$OUT/mapped.json" "$OUT/mapped_bad_coverage.json" \
    'doc["result"]["coverage"] = 0.99; doc["observations"][0]["attrs"]["coverage"] = 0.99'
  expect_fail "a result claiming coverage 0.99" "$PY" "$HERE/a7_checks.py" mapped "$OUT/mapped_bad_coverage.json" \
    "$LOG" --truth "$OUT/mapped_truth.json" || ok=0
  mutate_log "$LOG" "$OUT/mapped_bad_nopath.jsonl" '
plan = next(e for e in events if e.get("kind") == "plan" and any(s["primitive"] == "nav_goal" for s in e["plan"]["steps"]))
plan["plan"]["steps"] = [s for s in plan["plan"]["steps"] if s["primitive"] != "path_check"]'
  expect_fail "a goal sent without its path_check" "$PY" "$HERE/a7_checks.py" mapped "$OUT/mapped.json" \
    "$OUT/mapped_bad_nopath.jsonl" --truth "$OUT/mapped_truth.json" || ok=0
  "$PY" - "arena/arena.laptop.yaml" "$OUT/arena_bad.yaml" <<'EOF'
import sys, yaml
doc = yaml.safe_load(open(sys.argv[1]))
next(o for o in doc["obstacles"] if o["id"] == "crate_1")["center"] = [1.0, 0.6]
yaml.safe_dump(doc, open(sys.argv[2], "w"), sort_keys=False)
EOF
  expect_fail "a true arena with crate_1 at (1.0, 0.6)" "$PY" "$HERE/a7_checks.py" mapped "$OUT/mapped.json" "$LOG" \
    --truth "$OUT/mapped_truth.json" --arena "$OUT/arena_bad.yaml" || ok=0
  run "$PY" "$HERE/a7_checks.py" mapped "$OUT/mapped.json" "$LOG" --truth "$OUT/mapped_truth.json" || ok=0
  MAPPED_LOG="$LOG"
else
  ok=0
fi
down
[ "$ok" -eq 1 ] && pass b || fail b "the map_area run"

# ===== c. the LLM key removed: the fallback
say "===== c. map_area with HIVE_AGENT_LLM_API_KEY removed (empty in the instances' environment; never printed)"
ok=1
if up HIVE_AGENT_LLM_API_KEY=; then
  map_area fallback
  if [ -n "${MAPPED_LOG:-}" ]; then
    expect_fail "item b's LLM run judged as a fallback run" "$PY" "$HERE/a7_checks.py" fallback "$OUT/mapped.json" \
      "$MAPPED_LOG" --truth "$OUT/mapped_truth.json" || ok=0
  else
    say "no item b run to judge as the bad case"; ok=0
  fi
  say "the LLM calls of the fallback run (errors only; the key is empty):"
  "$PY" - "$LOG" <<'EOF'
import json, sys
calls = [json.loads(line) for line in open(sys.argv[1]) if '"llm_call"' in line]
calls = [c for c in calls if c.get("kind") == "llm_call"]
for c in calls[:3]:
    print(f"  llm_call {c.get('endpoint_model')}: option {c.get('option_id')}, error {c.get('error')}")
print(f"  {len(calls)} llm_call events, {sum(1 for c in calls if c.get('error') is None)} answered")
EOF
  run "$PY" "$HERE/a7_checks.py" fallback "$OUT/fallback.json" "$LOG" --truth "$OUT/fallback_truth.json" || ok=0
else
  ok=0
fi
down
[ "$ok" -eq 1 ] && pass c || fail c "the fallback run"

# ===== d. cancel mid-run
say "===== d. map_area canceled once $CAR drives (>= ${CANCEL_MIN_S} s in, wheels > $CANCEL_MPS m/s for ${CANCEL_DRIVING_S} s)"
ok=1
if up; then
  TRIGGER="$OUT/cancel.trigger"
  oncar "$PY" "$HERE/a6_probe.py" watch --seconds $((CANCEL_BUDGET_S + 15)) --out "$OUT/cancel_watch.jsonl" \
    >"$OUT/cancel_watch.log" 2>&1 &
  watch_pid=$!
  "$PY" - "$TRIGGER" "$CAR" "$CANCEL_MIN_S" "$CANCEL_DRIVING_S" "$CANCEL_MPS" "$CANCEL_BUDGET_S" <<'EOF' &
# test harness: make the trigger file once the emulator truth shows the car driving
import subprocess, sys, time
from pathlib import Path
sys.path.insert(0, "scripts")
import a6_probe
trigger, car = Path(sys.argv[1]), sys.argv[2]
min_s, driving_s, mps, budget = (float(v) for v in sys.argv[3:7])
start, since = time.time(), None
proc = subprocess.Popen([sys.executable, "-u", str(a6_probe.EMU_CTL), "watch", "--seconds", f"{budget:g}", "--hz", "20"],
                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
for line in proc.stdout:
    e = a6_probe.truth_event(line, car, time.time())
    if e is None:
        continue
    speed = max(abs(e["vl"]), abs(e["vr"]))
    since = (since or e["ts"]) if speed > mps else None
    if since is not None and e["ts"] - start >= min_s and e["ts"] - since >= driving_s:
        trigger.touch()
        print(f"[a7] cancel trigger +{e['ts'] - start:.2f} s: truth {car} ({e['x']:.3f}, {e['y']:.3f}) wheels "
              f"{e['vl']:.3f} / {e['vr']:.3f} m/s for {e['ts'] - since:.2f} s", flush=True)
        break
else:
    print(f"[a7] cancel trigger: {car} never drove {driving_s:g} s in {budget:g} s", flush=True)
proc.terminate()
EOF
  trigger_pid=$!
  sleep 2
  map_area canceled --cancel-when "$TRIGGER"
  wait "$trigger_pid"
  wait "$watch_pid" || { say "the watch did not see guard, Nav2 and truth"; ok=0; }
  mutate "$OUT/canceled.json" "$OUT/canceled_bad.json" 'doc["status"] = "succeeded"'
  expect_fail "an outcome that was not canceled" "$PY" "$HERE/a7_checks.py" cancel "$OUT/canceled_bad.json" \
    "$OUT/cancel_watch.jsonl" "$LOG" || ok=0
  run "$PY" "$HERE/a7_checks.py" cancel "$OUT/canceled.json" "$OUT/cancel_watch.jsonl" "$LOG" || ok=0
else
  ok=0
fi
down
[ "$ok" -eq 1 ] && pass d || fail d "the cancel"

say "the fleet and the nav stack are down"
verdict
