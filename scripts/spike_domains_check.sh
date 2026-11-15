#!/usr/bin/env bash
# Gate for the A0E spike: three rclpy contexts in one process, each in its own ROS domain.
# PASS only when context i's topic is visible in domain i, carries data there, and is visible in
# no other listed domain (nor in the Hive and emulator-control domains).
#
#   scripts/spike_domains_check.sh                 the three car domains of fleet.laptop.yaml
#   scripts/spike_domains_check.sh 91 91 91        a deliberately bad case: must print FAIL
#
# The expected domains always come from fleet.laptop.yaml; the arguments only change where the
# spike process really puts its contexts. Every absence is read with the same command that shows
# the topic present in its own domain (positive control), without the ros2 daemon.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
# shellcheck source=scripts/ros_local_env.sh
source "$HERE/ros_local_env.sh"
PY="$ROOT/.venv/bin/python"; [ -x "$PY" ] || PY=python3

mapfile -t EXPECT < <("$PY" - "$ROOT" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1] + "/scripts")
import fleet
data = fleet.load_fleet(sys.argv[1] + "/fleet.laptop.yaml")
problems = fleet.validate_fleet(data, "laptop")
if problems:
    sys.exit("fleet.laptop.yaml does not validate: " + "; ".join(problems))
for robot in data["robots"]:
    print(robot["domain_id"])
EOF
)
[ "${#EXPECT[@]}" -eq 3 ] || { echo "SPIKE: FAIL (could not read three car domains from fleet.laptop.yaml)"; exit 1; }
if [ "$#" -gt 0 ]; then ACTUAL=("$@"); else ACTUAL=("${EXPECT[@]}"); fi
OTHERS=(77 99)

echo "expected domains (fleet.laptop.yaml): ${EXPECT[*]}   spike started with: ${ACTUAL[*]}   RMW=$RMW_IMPLEMENTATION"
"$PY" "$HERE/spike_domains.py" 60 "${ACTUAL[@]}" &
SPIKE_PID=$!
trap 'kill "$SPIKE_PID" 2>/dev/null; wait "$SPIKE_PID" 2>/dev/null' EXIT
sleep 3
kill -0 "$SPIKE_PID" 2>/dev/null || { echo "SPIKE: FAIL (spike process died)"; exit 1; }

topics_in() {   # all /spike_ctx_* topics visible in domain $1, one line, daemon-free
  local out
  out="$(ROS_DOMAIN_ID="$1" timeout 30 ros2 topic list --no-daemon --spin-time 3 2>&1)" \
    || { echo "QUERY-FAILED: $(tail -1 <<<"$out")"; return 2; }
  { grep -E '^/spike_ctx_[0-9]+$' <<<"$out" || true; } | sort | tr '\n' ' '   # no match is an answer, not an error
}

fail=0
for i in 0 1 2; do
  d="${EXPECT[$i]}"
  seen="$(topics_in "$d")" || { echo "domain $d: $seen"; fail=1; continue; }
  want="/spike_ctx_$i "
  if [ "$seen" = "$want" ]; then verdict=ok; else verdict=WRONG; fail=1; fi
  echo "domain $d: sees [ ${seen}]  expected [ ${want}]  $verdict"
  data="$(ROS_DOMAIN_ID="$d" timeout 20 ros2 topic echo --no-daemon --once "/spike_ctx_$i" std_msgs/msg/String 2>&1 | grep -m1 '^data:')"
  if [ -n "$data" ]; then echo "domain $d: /spike_ctx_$i $data"; else echo "domain $d: no message on /spike_ctx_$i  WRONG"; fail=1; fi
done
for d in "${OTHERS[@]}"; do
  seen="$(topics_in "$d")" || { echo "domain $d: $seen"; fail=1; continue; }
  if [ -z "$seen" ]; then verdict=ok; else verdict=WRONG; fail=1; fi
  echo "domain $d: sees [ ${seen}]  expected [ ]  $verdict"
done

if [ "$fail" -eq 0 ]; then echo "SPIKE: PASS (one process, three contexts, each topic only in its own domain)"; exit 0; fi
echo "SPIKE: FAIL"; exit 1
