#!/usr/bin/env bash
# Start the A10 peer localizer of one tracked car (docs/TRACKING.md): its observer, parked and localized on its own
# map, tracks it in its lidar scans; hive_car_stack.peer_localizer publishes the tracked car's pose, localization
# state and TF in the tracked car's domain and the observer lease in the observer's.
#
#   scripts/track_up.sh <tracked> --observer <observer> --at <location_id> --initial X,Y,YAW
#
# --at and --initial are operator input (evidence "operator"): where the tracked car stands, in the observer's map
# frame. On the laptop the self-check plays the operator from emulator truth; an agent never does.
# Refused, before anything starts, when: the parameters do not build (scripts/track_params.py build: localization
# tracked, this observer, known footprints and lidar facts, the arena's perception.navigate_to_tracked), --at is not
# a zone of the arena or --initial is not inside it (track_params.py start), or a localizer this script started for
# the car is alive (runs/track/<tracked>.env). The localizer itself refuses (exit 2) unless within 20 s the observer's
# map, its localization ok with an epoch, its guard idle and its TF are there, and (exit 3) when another one runs in
# the tracked domain.
# UP only when the tracked domain's /hive/track_state shows the track measured (updates >= UP_UPDATES, not lost, not
# ambiguous; ok stays false, reason "unconfirmed", until navigate_to's confirm_track drive) and the observer's domain
# shows /hive/observer_lease for the car; a wrong --initial finds no car there and FAILs. Otherwise the log's tail is
# printed and the localizer is stopped (SIGINT, then TERM, then KILL).
#
# State: runs/track/<timestamp>/<tracked>/ (track-params.json, the maps, start.json, localizer.log) and
# runs/track/<tracked>.env (read by scripts/track_down.sh and scripts/nav_up.sh).
# Last line: TRACK: UP or TRACK: FAIL. Exit status: 0 up, 1 fail, 2 usage.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PY="$ROOT/.venv/bin/python"
STATE_DIR="$ROOT/runs/track"
READY_TIMEOUT_S="${HIVE_TRACK_READY_TIMEOUT_S:-40}"
UP_UPDATES=3
say() { echo "[track] $*"; }
fail() { echo "TRACK: FAIL"; exit 1; }
usage() { echo "usage: track_up.sh <tracked> --observer <observer> --at <location_id> --initial X,Y,YAW" >&2; exit 2; }

[ $# -ge 1 ] && [ "${1#-}" = "$1" ] || usage
TRACKED="$1"; shift
OBSERVER=""; AT=""; INITIAL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --observer) [ $# -ge 2 ] || usage; OBSERVER="$2"; shift 2 ;;
    --at) [ $# -ge 2 ] || usage; AT="$2"; shift 2 ;;
    --initial) [ $# -ge 2 ] || usage; INITIAL="$2"; shift 2 ;;
    *) usage ;;
  esac
done
[ -n "$OBSERVER" ] && [ -n "$AT" ] && [ -n "$INITIAL" ] || usage
cd "$ROOT" || fail
[ -x "$PY" ] || { say "no $PY"; fail; }
CURRENT="$STATE_DIR/$TRACKED.env"

if [ -f "$CURRENT" ]; then
  # shellcheck disable=SC1090
  source "$CURRENT"
  if [ -n "${TRACK_PGID-}" ] && kill -0 -- "-$TRACK_PGID" 2>/dev/null; then
    say "REFUSED: the peer localizer of $TRACKED started by this script is alive (pgid $TRACK_PGID): scripts/track_down.sh $TRACKED"
    fail
  fi
  rm -f "$CURRENT"
fi
profile="$("$PY" "$HERE/fleet.py" profile 2>&1)" || { say "no fleet profile: $profile"; fail; }
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$STATE_DIR/$STAMP/$TRACKED"
mkdir -p "$OUT"
"$PY" "$HERE/track_params.py" build "$TRACKED" --observer "$OBSERVER" --out "$OUT" >/dev/null || fail
initial="$("$PY" "$HERE/track_params.py" start "$AT" --initial "$INITIAL")" || fail
say "$TRACKED ($profile) observed by $OBSERVER: the operator places it at $AT, initial $initial (evidence operator)"

# shellcheck source=scripts/ros_env.sh
source "$HERE/ros_env.sh" "$TRACKED" || { say "REFUSED: no ROS environment for $TRACKED"; fail; }
export PYTHONPATH="$ROOT/hive_car_stack${PYTHONPATH:+:$PYTHONPATH}"
setsid "$PY" -m hive_car_stack.peer_localizer --params "$OUT/track-params.json" --initial "$initial" --at "$AT" \
  --out "$OUT" >"$OUT/localizer.log" 2>&1 &
PGID=$!
printf 'TRACK_PGID=%s\nTRACK_ROBOT=%s\nTRACK_OBSERVER=%s\nTRACK_DIR=%s\n' "$PGID" "$TRACKED" "$OBSERVER" "$OUT" \
  >"$CURRENT"
say "started the peer localizer (pgid $PGID, log $OUT/localizer.log)"

# the first track_state that shows the car measured, and the observer's lease for it, while the localizer lives;
# exit 0 up, 1 timed out, 3 the localizer exited
if msg="$("$PY" - "$OUT/track-params.json" "$PGID" "$READY_TIMEOUT_S" "$UP_UPDATES" <<'EOF'
import json, os, sys, time
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String
doc = json.load(open(sys.argv[1]))
pid, timeout, need = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
seen = {"track": None, "lease": None}
nodes, ex = [], []
for key, domain, topic in (("track", doc["tracked"]["domain_id"], doc["topics"]["track_state"]),
                           ("lease", doc["observer"]["domain_id"], doc["topics"]["lease"])):
    c = Context(); rclpy.init(context=c, domain_id=domain, args=[])
    n = rclpy.create_node(f"track_up_probe_{os.getpid()}", context=c, enable_rosout=False,
                          start_parameter_services=False)
    n.create_subscription(String, topic, lambda m, k=key: seen.__setitem__(k, json.loads(m.data)), 10)
    e = SingleThreadedExecutor(context=c); e.add_node(n); ex.append(e)
def up():
    t, lease = seen["track"], seen["lease"]
    return (t is not None and t.get("updates", 0) >= need and not t.get("lost") and not t.get("ambiguous")
            and lease is not None and lease.get("tracked") == doc["tracked"]["id"])
end = time.monotonic() + timeout
while time.monotonic() < end and not up():
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        print(f"the peer localizer exited; last track_state {json.dumps(seen['track'])}"); sys.exit(3)
    for e in ex:
        e.spin_once(timeout_sec=0.05)
if not up():
    print(f"not up in {timeout:g} s: track_state {json.dumps(seen['track'])}, lease {json.dumps(seen['lease'])}")
    sys.exit(1)
t = seen["track"]
print(f"track_state ok={t['ok']} reason={t['reason']} epoch={t['epoch']} updates={t['updates']} "
      f"sigma_xy_m={t['sigma_xy_m']}; lease {json.dumps(seen['lease'])}")
EOF
)"; then
  say "$msg"
  say "stop: scripts/track_down.sh $TRACKED"
  echo "TRACK: UP"
  exit 0
fi
say "$msg"
tail -n 15 "$OUT/localizer.log" | sed 's/^/[track]   /'
bash "$HERE/track_down.sh" "$TRACKED" >/dev/null 2>&1
fail
