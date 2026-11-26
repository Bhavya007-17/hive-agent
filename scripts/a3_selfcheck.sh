#!/usr/bin/env bash
# The Phase A3 laptop self-check, items a to d, every judge first on a deliberately bad case.
# Car code is only parsed (fetch clones, the index parses); nothing of a car repo is built or run. No ROS needed.
#
#   scripts/a3_selfcheck.sh
#
# setup  knowledge/fetch.py (clones at the fleet pins, read-only), scripts/hive-agent index --all
# a  the expected-facts judge FAILs on a spoiled copy of knowledge/expected/lid-bot-ws.yaml, then every expected
#    fact is in the index exactly (value, class, file:lines, method); the lid-bot-ws facts table; extractor tests
# b  body lint REFUSES a stale index (a pin bump in a copy of the repo), FAILs with wheel_base_m 0.25 citing
#    motor_commands.py:32 (the real body file, restored after), then the lidar body is clean
# c  body lint FAILs on a copy whose camera topic is in no manifest, then the gap report of all three cars
# d  ask REFUSES a stale index and its judge FAILs on that output, then the two questions with cited answers
# iso  scripts/check_isolation.sh and the rule-7 grep
#
# Raw output: runs/selfcheck/a3/<timestamp>/selfcheck.log. Last line: A3 SELF-CHECK: PASS or FAIL.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
HA="$HERE/hive-agent"
OUT="$ROOT/runs/selfcheck/a3/$(date -u +%Y%m%dT%H%M%S)"
TMP="$OUT/tmp"
mkdir -p "$TMP"
exec > >(tee -a "$OUT/selfcheck.log") 2>&1
say() { echo "[a3] $*"; }
run() { echo "\$ $*"; "$@"; }
declare -A VERDICT
pass() { VERDICT[$1]=PASS; say "ITEM $1: PASS"; }
fail() { VERDICT[$1]=FAIL; say "ITEM $1: FAIL - $2"; }
expect_fail() {  # name, command...: the bad case must be refused
  local name="$1"; shift
  if "$@"; then say "BAD CASE NOT REFUSED: $name"; return 1; fi
  say "bad case refused as it must be: $name"; return 0
}
BODY=""; BACKUP=""
restore() { if [ -n "$BACKUP" ] && [ -f "$BACKUP" ]; then cp "$BACKUP" "$BODY"; say "restored $BODY"; BACKUP=""; fi; }
trap restore EXIT

profile="$(python3 "$HERE/fleet.py" profile 2>&1)"
say "profile: $profile"
[ "$profile" = "laptop" ] || { say "this is the LAPTOP self-check; item e (desktop) belongs to Phase D"; echo "A3 SELF-CHECK: FAIL"; exit 1; }
say "commit: $(git -C "$ROOT" rev-parse --short HEAD)  tree: $(git -C "$ROOT" status --short | wc -l) changed path(s)"
git -C "$ROOT" status --short
# robot ids and roles come from the fleet file and the bodies, never from literals here
"$PY" "$HERE/a1_checks.py" roles | tee "$OUT/roles.txt"
role() { sed -n "s/^role $1 \([a-z0-9_]*\)$/\1/p" "$OUT/roles.txt"; }
CAM="$(role camera)"; LIDAR="$(role lidar)"; GRIP="$(role gripper)"
[ -n "$CAM" ] && [ -n "$LIDAR" ] && [ -n "$GRIP" ] || { say "roles not resolved"; echo "A3 SELF-CHECK: FAIL"; exit 1; }

tmp_root() {  # a copy of what lint / index / ask read (no cache: the index is already built)
  local dir="$TMP/$1"
  mkdir -p "$dir/knowledge"
  cp -r "$ROOT/robots" "$ROOT/fleet.laptop.yaml" "$ROOT/fleet.desktop.yaml" "$dir/"
  cp -r "$ROOT/knowledge/index" "$ROOT/knowledge/emulated" "$dir/knowledge/"
  [ -d "$ROOT/knowledge/observed" ] && cp -r "$ROOT/knowledge/observed" "$dir/knowledge/"
  echo "$dir"
}

say "== setup: fetch the car repos at their pins, build the indexes"
setup=0
run "$PY" "$ROOT/knowledge/fetch.py" --profile laptop || setup=1
run "$HA" index --all --profile laptop || setup=1
[ "$setup" = 0 ] || { say "setup failed"; echo "A3 SELF-CHECK: FAIL"; exit 1; }
LID_HEAD="$(git -C "$ROOT/knowledge/cache/$LIDAR/lid-bot-ws" rev-parse HEAD)"
LID_PARENT="$(git -C "$ROOT/knowledge/cache/$LIDAR/lid-bot-ws" rev-parse HEAD~1)"
say "lid-bot-ws cache HEAD $LID_HEAD (its parent $LID_PARENT is used as a bumped pin below)"

say "== item a: lid-bot-ws facts, each with file:line"
afail=0
EXPECTED="$ROOT/knowledge/expected/lid-bot-ws.yaml"
sed -e 's/value: 0.2032/value: 0.25/' -e '/time_based_stop/s/class: inferred/class: declared/' "$EXPECTED" >"$TMP/spoiled-expected.yaml"
expect_fail "expected list with wheel_base 0.25 and the inferred stop filed as declared" \
  "$PY" "$HERE/a3_checks.py" expected "$ROOT/knowledge/index/$LIDAR.json" "$TMP/spoiled-expected.yaml" || afail=1
run "$PY" "$HERE/a3_checks.py" expected "$ROOT/knowledge/index/$LIDAR.json" "$EXPECTED" || afail=1
say "the lid-bot-ws rows of the facts table (all of them):"
"$HA" facts "$LIDAR" --profile laptop >"$OUT/facts.txt" || afail=1
grep -E "^KEY|[[:space:]]lid-bot-ws:" "$OUT/facts.txt"
tail -1 "$OUT/facts.txt"
run "$PY" -m pytest -q -p no:cacheprovider "$ROOT/hive_agent/test/test_knowledge_expected.py" \
  "$ROOT/hive_agent/test/test_knowledge_extract.py" 2>&1 | tail -1
[ "${PIPESTATUS[0]}" = 0 ] || afail=1
[ "$afail" = 0 ] && pass a || fail a "see above"

say "== item b: lint $LIDAR"
bfail=0
STALE="$(tmp_root stale)"
run "$PY" "$HERE/a3_checks.py" bump-pin "$STALE" lid-bot-ws "$LID_PARENT" || bfail=1
"$PY" "$HERE/body_lint.py" --root "$STALE" --profile laptop "$LIDAR" >"$OUT/b_stale.txt" 2>&1
code=$?; cat "$OUT/b_stale.txt"
if [ "$code" != 0 ] && grep -q "stale" "$OUT/b_stale.txt"; then say "bad case refused as it must be: stale index (exit $code)"
else say "BAD CASE NOT REFUSED: stale index (exit $code)"; bfail=1; fi
BODY="$ROOT/robots/$LIDAR.yaml"; BACKUP="$TMP/body-backup.yaml"; cp "$BODY" "$BACKUP"
run "$PY" "$HERE/a3_checks.py" set-value "$BODY" wheel_base_m 0.2032 0.25 || bfail=1
"$PY" "$HERE/body_lint.py" --profile laptop "$LIDAR" >"$OUT/b_wheel.txt" 2>&1
code=$?; cat "$OUT/b_wheel.txt"
if [ "$code" != 0 ] && grep "drive.wheel_base_m" "$OUT/b_wheel.txt" | grep -q "motor_commands.py:32"; then
  say "bad case refused as it must be: wheel_base_m 0.25, the FAIL cites motor_commands.py:32 (exit $code)"
else say "BAD CASE NOT REFUSED: wheel_base_m 0.25 (exit $code)"; bfail=1; fi
restore
run git -C "$ROOT" diff --stat -- "robots/$LIDAR.yaml"
git -C "$ROOT" diff --quiet -- "robots/$LIDAR.yaml" && say "reverted: robots/$LIDAR.yaml equals the commit" \
  || { say "robots/$LIDAR.yaml still differs from the commit"; bfail=1; }
run "$PY" "$HERE/body_lint.py" --profile laptop "$LIDAR" >"$OUT/b_clean.txt" 2>&1 || bfail=1
grep -vE "^GAP" "$OUT/b_clean.txt"
say "($(grep -c '^GAP' "$OUT/b_clean.txt") gap lines, in item c)"
run python3 "$HERE/body.py" lint | tail -1
[ "${PIPESTATUS[0]}" = 0 ] || bfail=1
[ "$bfail" = 0 ] && pass b || fail b "see above"

say "== item c: gap report, all three cars"
cfail=0
BADCAM="$(tmp_root badcam)"
run "$PY" "$HERE/a3_checks.py" set-value "$BADCAM/robots/$CAM.yaml" topic /camera/camera/color/image_raw /camera/nope || cfail=1
"$PY" "$HERE/body_lint.py" --root "$BADCAM" --profile laptop "$CAM" >"$OUT/c_bad.txt" 2>&1
code=$?; grep -vE "^GAP" "$OUT/c_bad.txt"
if [ "$code" != 0 ] && grep -E "^FAIL" "$OUT/c_bad.txt" | grep -q "/camera/nope"; then
  say "bad case refused as it must be: a camera topic in no fact and no manifest (exit $code)"
else say "BAD CASE NOT REFUSED: camera topic /camera/nope (exit $code)"; cfail=1; fi
run "$PY" "$HERE/body_lint.py" --profile laptop --gaps-only >"$OUT/c_gaps.txt" 2>&1 || cfail=1
cat "$OUT/c_gaps.txt"
for rid in "$CAM" "$LIDAR" "$GRIP"; do
  n="$(grep -c "^GAP   $rid: waits on D0" "$OUT/c_gaps.txt")"
  say "$rid: $(grep -c "^GAP   $rid:" "$OUT/c_gaps.txt") gaps, $n waiting on D0"
  [ "$n" -gt 0 ] || cfail=1
done
for rid in "$CAM" "$GRIP"; do
  grep -q "^GAP   $rid: .*no repo listed for this robot" "$OUT/c_gaps.txt" || { say "$rid: no 'no repo' gap line"; cfail=1; }
done
[ "$cfail" = 0 ] && pass c || fail c "see above"

say "== item d: ask"
dfail=0
Q1="what does the car do if commands stop arriving?"
Q2="what baud does the ESP use?"
expect_fail "ask over a stale index" "$HA" --root "$STALE" ask "$LIDAR" "$Q1" --profile laptop >"$OUT/d_stale.txt" 2>&1 \
  || dfail=1
cat "$OUT/d_stale.txt"
grep -q "stale" "$OUT/d_stale.txt" || { say "the refusal does not say stale"; dfail=1; }
REQ1=("lid-bot-ws:src/motor_logic/motor_logic.ino:42-57" "ino.motor_logic.loop.time_based_stop = false  (inferred")
REQ2=("ino.motor_logic.serial.baud = 9600  (declared, lid-bot-ws:src/motor_logic/helpers.cpp:18"
      "serial.motor_commands.baud = 9600  (declared, lid-bot-ws:src/esp_bridge/esp_bridge/motor_commands.py:27")
expect_fail "the answer judge on the refused (stale) output" "$PY" "$HERE/a3_checks.py" require "$OUT/d_stale.txt" \
  "${REQ1[@]}" || dfail=1
run "$HA" ask "$LIDAR" "$Q1" --profile laptop >"$OUT/d_q1.txt" 2>&1 || dfail=1
cat "$OUT/d_q1.txt"
run "$PY" "$HERE/a3_checks.py" require "$OUT/d_q1.txt" "${REQ1[@]}" || dfail=1
run "$HA" ask "$LIDAR" "$Q2" --profile laptop >"$OUT/d_q2.txt" 2>&1 || dfail=1
cat "$OUT/d_q2.txt"
run "$PY" "$HERE/a3_checks.py" require "$OUT/d_q2.txt" "${REQ2[@]}" || dfail=1
[ "$dfail" = 0 ] && pass d || fail d "see above"

say "== isolation"
ifail=0
run bash "$HERE/check_isolation.sh" | tail -1
[ "${PIPESTATUS[0]}" = 0 ] || ifail=1
out="$(git -C "$ROOT" grep -nE '(camera|lidar|gripper)_01' -- hive_agent/hive_agent)"
say "rule-7 grep over hive_agent/hive_agent: ${out:-empty}"
[ -z "$out" ] || ifail=1
[ "$ifail" = 0 ] && pass iso || fail iso "see above"

say "== tests of this phase"
run "$PY" -m pytest -q -p no:cacheprovider "$ROOT"/hive_agent/test/test_knowledge_*.py "$HERE/tests/test_body_lint.py" \
  "$HERE/tests/test_a3_checks.py" "$HERE/tests/test_fleet.py" "$HERE/tests/test_body.py" 2>&1 | tail -1

all=PASS
for item in a b c d iso; do
  say "item $item: ${VERDICT[$item]:-FAIL}"
  [ "${VERDICT[$item]:-FAIL}" = PASS ] || all=FAIL
done
say "raw output: $OUT/selfcheck.log"
echo "A3 SELF-CHECK: $all"
[ "$all" = PASS ]
