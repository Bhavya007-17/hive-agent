#!/usr/bin/env bash
# Falsification of the A10 track core tests by mutation (self-check a): a no-op mutant must pass them, and each
# anchored mutant of track_core.py must make them fail. A mutant whose anchor is not found exactly once fails the
# gate (the code moved: update the anchor, never drop the mutant).
#
#   scripts/a10_mutants.sh [OUT_DIR]
#
# Each mutant is a copy of hive_car_stack/hive_car_stack with one text replacement, put first on PYTHONPATH; the
# tests are hive_car_stack/test/test_track_core.py (pure: no ROS). Last line: A10 MUTANTS: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
OUT="${1:-$ROOT/runs/scratch/a10/mutants}"
rm -rf "$OUT"; mkdir -p "$OUT"
cd "$ROOT" || exit 2
TESTS=(hive_car_stack/test/test_track_core.py)
T=hive_car_stack/hive_car_stack/track_core.py
failed=0

mutant() {  # name, file, old text, new text (empty old = no-op)
  local name="$1" file="$2" old="$3" new="$4" dir="$OUT/$1" rc line
  mkdir -p "$dir"; cp -r hive_car_stack/hive_car_stack "$dir/"
  if ! "$PY" - "$dir/hive_car_stack/${file#hive_car_stack/hive_car_stack/}" "$old" "$new" <<'PY'; then
import sys
path, old, new = sys.argv[1:]
text = open(path, encoding="utf-8").read()
if old and text.count(old) != 1:
    sys.exit(f"anchor found {text.count(old)} times")
open(path, "w", encoding="utf-8").write(text.replace(old, new) if old else text)
PY
    echo "FAIL  $name: anchor missing in $file"; failed=1; return
  fi
  PYTHONPATH="$dir:$ROOT/hive_car_stack/test" "$PY" -m pytest -q -p no:cacheprovider -o pythonpath= \
    -o addopts= "${TESTS[@]}" >"$dir.log" 2>&1
  rc=$?; line="$(tail -n 1 "$dir.log")"
  if ! grep -q "$dir/hive_car_stack" <("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import hive_car_stack.track_core as m; print(m.__file__)' "$dir" 2>&1); then
    echo "FAIL  $name: the mutant copy is not the one imported"; failed=1; return
  fi
  if [ -z "$old" ]; then
    if [ $rc -eq 0 ]; then echo "ok    $name: tests pass  ($line)"; else echo "FAIL  $name: tests fail on the real code ($line)"; failed=1; fi
  elif [ $rc -ne 0 ] && ! grep -q "no tests ran\|ERROR collecting\|ImportError" "$dir.log"; then
    echo "ok    $name: KILLED  ($line)"
  else
    echo "FAIL  $name: SURVIVED or broke collection ($line)"; failed=1
  fi
}

echo "tests: ${TESTS[*]}"
mutant noop "$T" "" ""
# self-check a, bad case 1: a map-static point is kept
mutant static_point_kept "$T" 'return outside | near' 'return outside'
mutant boundary_ignored "$T" 'return outside | near' 'return near'
mutant initial_footprint_not_cleared "$T" 'cleared = clear_box(grid, box, initial_pose, clear_margin_m)' 'cleared = grid'
# self-check a, bad case 2: a car-sized cluster is rejected (and its converse: a wall passes as a car)
mutant size_gate_tiny "$T" 'if diameter(pts) > box.diagonal + 3.0 * params.noise_sigma_m:' 'if diameter(pts) > 0.05:'
mutant oversize_never "$T" 'return "oversize"' 'return "car"'
# self-check a, bad case 3: an ambiguity is not flagged
mutant ambiguity_off "$T" 'ambiguous = oversize or candidates >= 2' 'ambiguous = False'
mutant gate_off "$T" 'inside = dist <= params.gate_chi2' 'inside = True'
mutant reacquire_uncapped "$T" 'gate_r = min(gate_r, params.reacquire_m)' 'gate_r = gate_r'
# a body needs its own box fit (A11 run 1: a released block beside the car): off, the split never, the split blind
mutant support_rule_off "$T" 'return len(idx) >= params.cluster.min_points and fit_of(idx).support >= params.min_support' 'return len(idx) >= params.cluster.min_points'
mutant oversize_split_off "$T" 'g = car_part(g)' 'g = None'
mutant split_hides_second_car "$T" '!= "car" or is_body(rest) or \' '!= "car" or \'
mutant split_hides_long_rest "$T" 'diameter(pts[rest]) >= min(params.box.length_m, params.box.width_m):' 'False:'
mutant body_pick_off "$T" 'if len(bodies) == 1:' 'if False:'
mutant body_pick_any "$T" 'if len(bodies) == 1:' 'if len(bodies) <= 1:'
# a crowded body is dropped (A11 runs 4-5: a block ahead of the car): off, any small body, an overlap short of the
# fit error, the bigger body's best box only, without its guards
mutant crowded_off "$T" 'is_body, crowded)' 'is_body, None)'
mutant crowded_any "$T" 'return float(np.min(depth)) > params.crowd_overlap_m' 'return True'
mutant crowded_overlap_weak "$T" 'return float(np.min(depth)) > params.crowd_overlap_m' 'return float(np.min(depth)) > -0.02'
mutant crowded_big_best "$T" 'cs, cb = plausible(fit_of(small)), plausible(fit_of(big))' 'cs, cb = plausible(fit_of(small)), fit_of(big).centre[None, :]'
mutant crowded_not_nearest "$T" $' or \\\n                nearness[big.tobytes()] > min(nearness[g.tobytes()] for g in in_gate):' ':'
mutant crowded_bigger_too "$T" 'if diameter(pts[small]) >= diameter(pts[big]) or \' 'if False or \'
# a plausible box is not seen through (A11 run 12: a block's boxes, the wall behind them): ignored, a seen-through
# body kept
mutant plausible_seen_through "$T" '(fit.through <= params.max_through)' '(fit.through >= 0)'
mutant crowded_seen_through_kept "$T" $'if not len(cs):\n            return True' $'if not len(cs):\n            return False'
# the measurement: occluders, beams past the box, the spread
mutant fit_occluder_costs "$T" 'occluded = (r < t - params.occlusion_tol_m) & ~is_own' 'occluded = np.zeros(r.shape, dtype=bool) & ~is_own'
mutant fit_ignores_beyond "$T" 'use = np.isfinite(t) & np.isfinite(r) & ~occluded' 'use = np.isfinite(t) & np.isfinite(r) & ~occluded & (r <= t)'
mutant fit_spread_dropped "$T" 'return Fit(mean, 0.5 * (cov + cov.T), best,' 'return Fit(mean, np.eye(2) * params.fit_step_m ** 2, best,'
# the EKF and coasting
mutant predict_ignores_command "$T" 'tv, tw = gv * vc, gw * wc' 'tv, tw = 0.0 * gv, 0.0 * gw'
mutant coast_forever "$T" $'lost = state.lost or (t - state.last_update) > params.coast_s\n        new = replace(state' $'lost = state.lost\n        new = replace(state'
mutant reacquired_keeps_confirmed "$T" 'new = replace(new, confirmed=False)' 'pass'
# confirmation (item 5)
mutant confirm_no_upper "$T" 'p.min_ratio <= ratio <= p.max_ratio and' 'p.min_ratio <= ratio and'
mutant confirm_no_lateral "$T" 'and lateral <= p.max_lateral * commanded and not amb' 'and not amb'
mutant confirm_ignores_ambiguity "$T" 'lateral <= p.max_lateral * commanded and not amb' 'lateral <= p.max_lateral * commanded'
mutant confirm_no_min_distance "$T" 'if commanded < p.min_distance_m:' 'if False:'
# the ok rule (item 4)
mutant ok_ignores_epoch "$T" 'if lease_epoch is None or observer.localization_epoch != lease_epoch:' 'if lease_epoch is None:'
mutant ok_ignores_observer_motion "$T" 'return observer.guard_mode == "idle" or (observer.guard_mode == "estop" and observer.guard_before_estop == "idle")' 'return True'
mutant ok_estop_after_motion "$T" 'observer.guard_mode == "estop" and observer.guard_before_estop == "idle")' 'observer.guard_mode == "estop")'
mutant ok_ignores_ambiguity "$T" $'if state.ambiguous:\n        return False, "ambiguous"' $'if False:\n        return False, "ambiguous"'
mutant ok_ignores_sigma "$T" 'if state.sigma_xy > params.sigma_max_m:' 'if False:'
mutant ok_ignores_confirmation "$T" 'if not state.confirmed:' 'if False:'
# the confirm strip (item 5)
mutant strip_checks_start_only "$T" 's = reach * i / steps' 's = 0.0 * i'
echo "A10 MUTANTS: $([ $failed -eq 0 ] && echo PASS || echo FAIL)"
exit $failed
