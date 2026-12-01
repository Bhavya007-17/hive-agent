#!/usr/bin/env bash
# Create / verify the HIVE workspace layout. Identical on laptop and desktop.
#
#   ~/hive_ws/src/agent    this repo
#   ~/hive_ws/src/hive     hive repo, branch feature/agent-integration, pinned commit
#   ~/hive_ws/ext/synapse  AgenticROS (Corebrum Synapse), pinned commit (outside src: colcon ignores it)
#
#   scripts/bootstrap_ws.sh                 clone what is missing, then verify the pins
#   scripts/bootstrap_ws.sh --verify-only   verify only; never clones, never checks out
#
# It never moves an existing checkout to another commit: a pin mismatch is reported and fails. Every robot's
# knowledge index must also be present and fresh against each fleet file's pins (scripts/index_check.py).
set -euo pipefail

# shellcheck source=scripts/pins.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/pins.sh"

VERIFY_ONLY=0
case "${1:-}" in
  --verify-only) VERIFY_ONLY=1 ;;
  "") ;;
  *) echo "usage: $0 [--verify-only]" >&2; exit 2 ;;
esac

fail=0
bad() { echo "FAIL  $*"; fail=1; }
good() { echo "ok    $*"; }

# The workspace must live in the Linux filesystem: never /mnt/*, never OneDrive.
check_location() {
  local real
  real="$(readlink -m "$1")"
  case "$real" in
    /mnt/*) bad "workspace path $real is under /mnt (Windows filesystem)"; return ;;
  esac
  case "$real" in
    *[Oo]ne[Dd]rive*) bad "workspace path $real is under OneDrive"; return ;;
  esac
  good "workspace path $real is in the Linux filesystem"
}

# verify_pin <dir> <expected commit prefix> <label>. A checkout has its own .git: a directory (a clone) or a file
# (a submodule in a `git clone --recursive` of hive-system: "gitdir: ../../.git/modules/<path>").
verify_pin() {
  local dir="$1" want="$2" label="$3" have
  if [ ! -e "$dir/.git" ]; then bad "$label: $dir is not a git checkout"; return; fi
  have="$(git -C "$dir" rev-parse HEAD)"
  case "$have" in
    "$want"*) good "$label at $have" ;;
    *) bad "$label at $have, pinned to $want" ;;
  esac
}

check_location "$HIVE_WS"
if [ "$fail" -ne 0 ]; then echo "BOOTSTRAP: FAIL"; exit 1; fi

if [ "$VERIFY_ONLY" -eq 0 ]; then
  mkdir -p "$HIVE_WS/src" "$HIVE_WS/ext"
  if [ ! -e "$HIVE_WS/src/hive/.git" ]; then
    git clone -q --branch "$HIVE_BRANCH" "$HIVE_REPO" "$HIVE_WS/src/hive"
    git -C "$HIVE_WS/src/hive" checkout -q --detach "$HIVE_COMMIT"
  fi
  if [ ! -e "$HIVE_WS/ext/synapse/.git" ]; then
    git clone -q "$SYNAPSE_REPO" "$HIVE_WS/ext/synapse"
    git -C "$HIVE_WS/ext/synapse" checkout -q --detach "$SYNAPSE_COMMIT"
  fi
fi

verify_pin "$HIVE_WS/src/hive" "$HIVE_COMMIT" "hive ($HIVE_BRANCH)"
verify_pin "$HIVE_WS/ext/synapse" "$SYNAPSE_COMMIT" "synapse"
if [ -e "$HIVE_WS/src/agent/.git" ]; then good "agent repo at $HIVE_WS/src/agent"; else bad "agent repo missing at $HIVE_WS/src/agent"; fi

# No stale or missing knowledge index passes (A9).
AGENT="$HIVE_WS/src/agent"
PY="$AGENT/.venv/bin/python"; [ -x "$PY" ] || PY=python3
if [ -f "$AGENT/scripts/index_check.py" ]; then
  if index_out="$("$PY" "$AGENT/scripts/index_check.py" --root "$AGENT")"; then
    echo "$index_out" | grep -v '^INDEX:'
  else
    echo "$index_out" | grep -v '^INDEX:'; bad "knowledge index missing or stale (scripts/index_check.py)"
  fi
fi

if [ "$fail" -ne 0 ]; then echo "BOOTSTRAP: FAIL"; exit 1; fi
echo "BOOTSTRAP: OK"
