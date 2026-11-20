#!/usr/bin/env bash
# Falsification of the A4 tests by mutation: a no-op mutant must pass them, and each anchored mutant of the vision,
# the scan classifier, the step-plan validator, the skills, the teach model, the LLM client and the acceptance hook
# must make them fail. A mutant whose anchor is not found exactly once fails the gate.
#
#   scripts/a4_mutants.sh [OUT_DIR]
#
# Each mutant is a copy of hive_agent/hive_agent with one text replacement, put first on PYTHONPATH; the tests are
# the A4 unit tests (vision, scan classifier and recorded scans, step plan, teach, LLM client, skills).
# Last line: A4 MUTANTS: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="${1:-$ROOT/runs/scratch/a4/mutants}"
rm -rf "$OUT"; mkdir -p "$OUT"
cd "$ROOT" || exit 2
set +u; source /opt/ros/jazzy/setup.bash; source "$HOME/hive_ws/install/setup.bash"; set -u
TESTS=(hive_agent/test/test_vision.py hive_agent/test/test_scan_classify.py hive_agent/test/test_scan_recorded.py
       hive_agent/test/test_step_plan.py hive_agent/test/test_teach_model.py hive_agent/test/test_teach_store.py
       hive_agent/test/test_llm_client.py hive_agent/test/test_skills.py hive_agent/test/test_reading.py
       hive_agent/test/test_teach_cli.py)
S=hive_agent/hive_agent/skills
failed=0

mutant() {  # name, file, old text, new text (empty old = no-op)
  local name="$1" file="$2" old="$3" new="$4" dir="$OUT/$1" rc line
  mkdir -p "$dir"; cp -r hive_agent/hive_agent "$dir/"
  if ! "$PY" - "$dir/hive_agent/${file#hive_agent/hive_agent/}" "$old" "$new" <<'PY'; then
import sys
path, old, new = sys.argv[1:]
text = open(path, encoding="utf-8").read()
if old and text.count(old) != 1:
    sys.exit(f"anchor found {text.count(old)} times")
open(path, "w", encoding="utf-8").write(text.replace(old, new) if old else text)
PY
    echo "FAIL  $name: anchor missing in $file"; failed=1; return
  fi
  PYTHONPATH="$dir:$ROOT/hive_agent/test:${PYTHONPATH:-}" "$PY" -m pytest -q -p no:cacheprovider -o pythonpath= \
    -o addopts= "${TESTS[@]}" >"$dir.log" 2>&1
  rc=$?; line="$(tail -n 1 "$dir.log")"
  if [ -z "$old" ]; then
    if [ $rc -eq 0 ]; then echo "ok    $name: tests pass  ($line)"; else echo "FAIL  $name: tests fail on the real code ($line)"; failed=1; fi
  elif [ $rc -ne 0 ] && ! grep -q "no tests ran\|ERROR collecting\|ImportError" "$dir.log"; then
    echo "ok    $name: KILLED  ($line)"
  else
    echo "FAIL  $name: SURVIVED or broke collection ($line)"; failed=1
  fi
}

echo "tests: ${TESTS[*]}"
mutant noop "$S/base.py" "" ""
# item a: the four HSV cases
mutant red_one_band_only "$S/vision.py" 'for lo, hi in profile.hue:' 'for lo, hi in profile.hue[:1]:'
mutant no_min_blob "$S/vision.py" 'if blob.area_px >= min_blob_px]' 'if True]'
mutant no_saturation_floor "$S/vision.py" '[lo, profile.s_min, profile.v_min]' '[lo, 0, profile.v_min]'
# item a: the step-plan validator (unknown primitive, over-limit arg) and its other rules
mutant plan_takes_unknown_primitive "hive_agent/hive_agent/skills/step_plan.py" \
  'if step.primitive not in PRIMITIVES and step.primitive not in LOCAL_STEPS:' 'if False:'
mutant plan_no_safety_caps "hive_agent/hive_agent/skills/step_plan.py" 'abs(value) <= cap' 'True'
mutant plan_no_fresh_order "hive_agent/hive_agent/skills/step_plan.py" \
  'elif step.primitive in SENSOR_STEPS and sensor not in fresh:' 'elif False:'
# item a: the scan classifier (synthetic and recorded scans)
mutant classify_no_margin "$S/scan_classify.py" 'r < base - margin_m' 'r < base'
mutant classify_one_vote_blocks "$S/scan_classify.py" 'votes >= params.blocked_votes' 'votes >= 1'
mutant classify_stale_passes "$S/scan_classify.py" 'if any(b <= a for a, b in zip(stamps, stamps[1:])):' 'if False:'
mutant classify_blind_passes "$S/scan_classify.py" 'if seen < need:' 'if False:'
# the skills and the runner
mutant stale_is_not_a_failure "$S/scan_route.py" 'if verdict.status == "unknown":' 'if False:'
mutant location_by_centroid "$S/camera.py" 'vision.locate(blob.contact_px, polygons)' 'vision.locate(blob.centroid_px, polygons)'
mutant blackout_inspected "$S/camera.py" 'if std < floor:' 'if False:'
mutant read_takes_the_repeated_message "$S/reading.py" 'if after is None or stamp is None or stamp > after:' 'if True:'
mutant read_step_any_message "$S/base.py" 'after=seen.get(topic) if p == "read" else None)' 'after=None)'
mutant precheck_ignores_stale_sensor "$S/base.py" 'if sid not in health.sensors_ok:' 'if False:'
mutant no_recovery "$S/base.py" 'options = skill.recovery_options(failure) if budget > 0 else None' 'options = None'
mutant accept_ignores_precheck "hive_agent/hive_agent/core/acceptance.py" 'if pre is not None:' 'if False:'
mutant stale_snapshot_counts_fresh "hive_agent/hive_agent/core/health.py" \
  'frozenset() if stale or not snapshot.mcp_alive else' ''
# teach data and the LLM client
mutant teach_from_other_profile "hive_agent/hive_agent/teach/model.py" 'if entry.profile != profile:' 'if False:'
mutant llm_takes_any_option "hive_agent/hive_agent/llm/client.py" \
  'option_id=(Literal[tuple(ids)], ...)' 'option_id=(StrictStr, ...)'
mutant llm_no_repair "hive_agent/hive_agent/llm/client.py" 'for attempt in (1, 2):' 'for attempt in (1,):'
echo "A4 MUTANTS: $([ $failed -eq 0 ] && echo PASS || echo FAIL)"
exit $failed
