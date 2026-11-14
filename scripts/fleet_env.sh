#!/usr/bin/env bash
# Set the ROS environment for one robot of the active fleet profile (bash only).
#
#   source scripts/fleet_env.sh <robot_id>       export into the current shell
#   scripts/fleet_env.sh <robot_id>              print the export lines (exit = resolver status)
#   eval "$(scripts/fleet_env.sh <robot_id>)"    same as source, but a refusal evals nothing
#                                                and eval still returns 0: prefer source
#
# The profile is HIVE_FLEET, else the HIVE_FLEET= line in the repo's .env; the values come
# from fleet.<profile>.yaml via `python3 scripts/fleet.py env <robot_id>`. It exports
# ROS_DOMAIN_ID and ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST, and ROS_STATIC_PEERS on the
# desktop profile (unset on laptop). On any refusal nothing is exported or printed on stdout.
# Sourced, it returns (never exits) and leaves the caller's set -e / set -u untouched.
# Exit / return status: 0 ok, 1 refused, 2 usage.
# Note: bash gives `source fleet_env.sh` with no robot id the CALLER's positional parameters;
# inside a script that has arguments, always pass the robot id explicitly.
#
# HIVE_FLEET_ROOT  tests only: directory holding fleet.*.yaml and .env, passed as --root.

if [ -z "${BASH_VERSION-}" ]; then
  echo "fleet_env.sh: bash is required" >&2
  # shellcheck disable=SC2317  # exit is reached when executed (not sourced) by another shell
  return 2 2>/dev/null || exit 2
fi

__hive_fleet_env() {
  local mode="$1"
  shift
  if [ "$#" -ne 1 ] || [ -z "$1" ] || [ "${1#-}" != "$1" ]; then
    echo "usage: source scripts/fleet_env.sh <robot_id>   or   scripts/fleet_env.sh <robot_id>" >&2
    return 2
  fi
  local robot="$1" here
  here="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return 1
  local -a root_args=()
  if [ -n "${HIVE_FLEET_ROOT-}" ]; then
    root_args=(--root "$HIVE_FLEET_ROOT")
  fi

  if [ "$mode" = exec ]; then
    python3 "$here/fleet.py" ${root_args[@]+"${root_args[@]}"} env "$robot"
    return
  fi

  # Sourced: resolve everything first, change the caller's shell only after all succeeded.
  local profile lines line value
  profile="$(python3 "$here/fleet.py" ${root_args[@]+"${root_args[@]}"} profile)" || return 1
  lines="$(python3 "$here/fleet.py" ${root_args[@]+"${root_args[@]}"} env "$robot")" || return 1
  # Defence in depth: eval only the exact line shapes fleet.py is allowed to print.
  while IFS= read -r line; do
    case "$line" in
      'export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST' | 'unset ROS_STATIC_PEERS') continue ;;
      'export ROS_DOMAIN_ID='*)
        value="${line#export ROS_DOMAIN_ID=}"
        case "$value" in '' | *[!0-9]*) ;; *) continue ;; esac ;;
      'export ROS_STATIC_PEERS='*)
        value="${line#export ROS_STATIC_PEERS=}"
        case "$value" in '' | *[!0-9.]*) ;; *) continue ;; esac ;;
    esac
    echo "fleet_env: refusing unexpected line from fleet.py: $line" >&2
    return 1
  done <<<"$lines"

  eval "$lines"
  echo "fleet_env: HIVE_FLEET=$profile robot=$robot ROS_DOMAIN_ID=${ROS_DOMAIN_ID-unset}" \
    "ROS_AUTOMATIC_DISCOVERY_RANGE=${ROS_AUTOMATIC_DISCOVERY_RANGE-unset}" \
    "ROS_STATIC_PEERS=${ROS_STATIC_PEERS-unset}" >&2
  return 0
}

if (return 0 2>/dev/null); then
  # Sourced. Calling the function as the left side of && keeps a caller's set -e from
  # aborting inside it; no helper variable or function is left behind in the caller's shell.
  __hive_fleet_env source "$@" && { unset -f __hive_fleet_env; return 0; }
  case "$?" in
    2) unset -f __hive_fleet_env; return 2 ;;
    *) unset -f __hive_fleet_env; return 1 ;;
  esac
fi

__hive_fleet_env exec "$@"
exit "$?"
