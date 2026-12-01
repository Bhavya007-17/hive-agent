#!/usr/bin/env bash
# A6 cancel probe (laptop, test only): does mission_cancel abort an in-flight nav_goal through the car's AgenticROS
# server? Nothing moves: a stand-in NavigateToPose server (scripts/nav_stub.py) answers in the car's domain, behind a
# rosbridge of this script on the car's port, so the emulators and the car stack must be down.
#
#   scripts/a6_cancel_probe.sh <robot_id> [--server <index.js>] [--out DIR]
#
# 1. positive control: a plain rclpy client cancels a stub goal (the stub must see the cancel)
# 2. scripts/a6_cancel_probe.mjs: run_mission [nav_goal] under a caller-chosen mission_id, mission_cancel while
#    the goal executes (agenticros/configs/<profile>/<robot_id>.json, the server of --server, default the build)
# Output in DIR (default runs/a6/cancel_probe/<UTC time>): control.jsonl, probe.jsonl, stub.jsonl, server.stderr.
# Judge it with: scripts/a6_checks.py cancel-probe DIR. Exit 0 when every step ran (not a verdict), 1 otherwise.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
# shellcheck source=scripts/pins.sh
source "$HERE/pins.sh"

ROBOT="${1:-}"; shift || true
[ -n "$ROBOT" ] && [ "${ROBOT#-}" = "$ROBOT" ] || { echo "usage: a6_cancel_probe.sh <robot_id> [--server F] [--out D]" >&2; exit 2; }
SERVER="$AGENTICROS_SERVER"; OUT=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --server) SERVER="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    *) echo "a6_cancel_probe.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done
PY="$ROOT/.venv/bin/python"
PROFILE="$("$PY" "$HERE/fleet.py" profile 2>/dev/null)" || { echo "REFUSED: no profile (HIVE_FLEET)"; exit 1; }
[ "$PROFILE" = laptop ] || { echo "REFUSED: laptop only (profile $PROFILE): Phase D proves the cancel on the car"; exit 1; }
PARAMS="$("$PY" "$HERE/car_params.py" resolve "$ROBOT")" || { echo "REFUSED: $ROBOT does not resolve"; exit 1; }
DOMAIN="$(printf '%s' "$PARAMS" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["domain_id"])')"
PORT="$(printf '%s' "$PARAMS" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["rosbridge_url"].rsplit(":",1)[1])')"
CONFIG="$ROOT/agenticros/configs/$PROFILE/$ROBOT.json"
[ -f "$CONFIG" ] && [ -f "$SERVER" ] || { echo "REFUSED: missing $CONFIG or $SERVER"; exit 1; }
OUT="${OUT:-$ROOT/runs/a6/cancel_probe/$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$OUT/home"

# shellcheck source=scripts/ros_env.sh
source "$HERE/ros_env.sh" "$ROBOT" || { echo "REFUSED: no ROS environment for $ROBOT"; exit 1; }
[ "$ROS_DOMAIN_ID" = "$DOMAIN" ] || { echo "REFUSED: ros_env.sh gave domain $ROS_DOMAIN_ID, car_params $DOMAIN"; exit 1; }
if ! command -v node >/dev/null 2>&1 && [ -s "$HOME/.nvm/nvm.sh" ]; then set +u; source "$HOME/.nvm/nvm.sh"; set -u; fi
if ss -ltn | grep -qE "127\.0\.0\.1:$PORT\b|:$PORT\s"; then
  echo "REFUSED: port $PORT already listens (emulators or a car stack up?): stop them first"; exit 1
fi

PGIDS=()
cleanup() {
  local g
  for g in "${PGIDS[@]}"; do kill -TERM -- "-$g" 2>/dev/null; done
  sleep 1
  for g in "${PGIDS[@]}"; do kill -KILL -- "-$g" 2>/dev/null; done
}
trap cleanup EXIT INT TERM

echo "[probe] $ROBOT: domain $DOMAIN, rosbridge 127.0.0.1:$PORT, server $SERVER, out $OUT"
# rosbridge_websocket and rosapi_node start with #!/usr/bin/env python3: the venv's, as fleet_up.sh
PATH="$ROOT/.venv/bin:$PATH" setsid ros2 launch rosbridge_server rosbridge_websocket_launch.xml "port:=$PORT" \
  address:=127.0.0.1 \
  >"$OUT/rosbridge.log" 2>&1 & PGIDS+=($!)
setsid "$PY" "$HERE/nav_stub.py" serve --run-s 15 >"$OUT/stub.jsonl" 2>"$OUT/stub.err" & PGIDS+=($!)
for _ in $(seq 1 60); do
  ss -ltn | grep -q ":$PORT " && grep -q '"ready"' "$OUT/stub.jsonl" && break
  sleep 0.5
done
ss -ltn | grep -q ":$PORT " || { echo "[probe] rosbridge did not listen"; tail -5 "$OUT/rosbridge.log"; exit 1; }

echo "[probe] 1/2 positive control"
timeout 30 "$PY" "$HERE/nav_stub.py" control >"$OUT/control.jsonl" 2>"$OUT/control.err"; rc=$?
cat "$OUT/control.jsonl"
sleep 0.5
echo "[probe] 2/2 run_mission [nav_goal] + mission_cancel through AgenticROS"
timeout 90 node "$HERE/a6_cancel_probe.mjs" "$SERVER" "$CONFIG" "$ROOT" "$OUT/home" "$ROBOT" nav_goal \
  "$OUT/stub.jsonl" >"$OUT/probe.jsonl"; prc=$?
cat "$OUT/probe.jsonl"
# the stub's goal runs 15 s unless canceled: wait for its end so a missed cancel shows as SUCCEEDED
for _ in $(seq 1 40); do
  [ "$(grep -c '"goal_end"' "$OUT/stub.jsonl")" -ge 2 ] && break
  sleep 0.5
done
cp "$OUT/home/server.stderr" "$OUT/server.stderr" 2>/dev/null || true
echo "[probe] stub events:"; cat "$OUT/stub.jsonl"
echo "[probe] out: $OUT"
[ "$rc" -eq 0 ] && [ "$prc" -eq 0 ]
