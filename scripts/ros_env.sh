#!/usr/bin/env bash
# The ROS environment of a process that talks to one robot's ROS domain (Phase A9; bash only).
#
#   source scripts/ros_env.sh <robot_id>    set it in the current shell
#   scripts/ros_env.sh <robot_id>           print it as env(1) arguments, one per line: every --unset=NAME
#                                           first (env takes no option after a NAME=value), then NAME=value
#     out="$(scripts/ros_env.sh <robot_id>)" && mapfile -t args <<<"$out" && env "${args[@]}" <command>
#
# The profile is HIVE_FLEET, else the HIVE_FLEET= line in the repo's .env (scripts/fleet.py profile).
#   laptop   scripts/ros_local_env.sh exactly (rmw_cyclonedds_cpp pinned to the loopback interface, LOCALHOST
#            discovery), then the robot's ROS domain (scripts/fleet_env.sh <robot_id>).
#   desktop  /opt/ros/jazzy; RMW_IMPLEMENTATION = car_rmw of fleet.desktop.yaml (refused while it is null: Phase D0
#            measures the cars' RMW); no loopback pin (CYCLONEDDS_URI, FASTRTPS_DEFAULT_PROFILES_FILE and
#            ROS_LOCALHOST_ONLY unset); then scripts/fleet_env.sh <robot_id>: the robot's domain, LOCALHOST
#            discovery and ROS_STATIC_PEERS=<the car's ip> (a placeholder robot is refused).
# The names it manages: RMW_IMPLEMENTATION ROS_DOMAIN_ID ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS
# ROS_LOCALHOST_ONLY CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE.
#
# Everything is resolved before anything changes: on a refusal nothing is set and nothing is printed on stdout.
# Sourced, it returns (never exits), leaves no helper behind and keeps the caller's set -e / set -u.
# Source an install overlay AFTER it (the ROS base it sources would otherwise go in front of the overlay); a shell
# that already has its overlay starts car-facing commands with the env(1) form instead.
# Every script that talks to a car's domain goes through it (scripts/tests/test_ros_env.py). Tools that address the
# laptop's emulated domains by number (the emulator world, spike_domains_check.sh, a0e_selfcheck.sh) and the Hive
# domain's scripts use scripts/ros_local_env.sh, its laptop base.
# Exit / return status: 0 ok, 1 refused, 2 usage. As for fleet_env.sh, always pass the robot id explicitly.
#
# HIVE_FLEET_ROOT  tests only: directory holding fleet.*.yaml and .env, passed as --root.

if [ -z "${BASH_VERSION-}" ]; then
  echo "ros_env.sh: bash is required" >&2
  # shellcheck disable=SC2317  # exit is reached when executed (not sourced) by another shell
  return 2 2>/dev/null || exit 2
fi

__hive_ros_env() {
  local mode="$1"
  shift
  if [ "$#" -ne 1 ] || [ -z "$1" ] || [ "${1#-}" != "$1" ]; then
    echo "usage: source scripts/ros_env.sh <robot_id>   or   scripts/ros_env.sh <robot_id>" >&2
    return 2
  fi
  local robot="$1" here profile rmw="" had_u=0 name pin
  here="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return 1
  local -a root_args=() unsets=() sets=()
  if [ -n "${HIVE_FLEET_ROOT-}" ]; then
    root_args=(--root "$HIVE_FLEET_ROOT")
  fi

  # 1. Resolve: the profile, the desktop's car RMW, the robot's domain lines (fleet_env.sh, executed: a dry run).
  profile="$(python3 "$here/fleet.py" ${root_args[@]+"${root_args[@]}"} profile)" || return 1
  case "$profile" in
    laptop) ;;
    desktop)
      rmw="$(python3 "$here/fleet.py" ${root_args[@]+"${root_args[@]}"} car-rmw)" || return 1
      if ! [[ "$rmw" =~ ^rmw_[a-z_]+$ ]]; then
        echo "ros_env: refusing car_rmw $rmw from scripts/fleet.py" >&2
        return 1
      fi
      if [ ! -f /opt/ros/jazzy/setup.bash ]; then
        echo "ros_env: no /opt/ros/jazzy/setup.bash on this desktop" >&2
        return 1
      fi ;;
    *)
      echo "ros_env: unknown profile $profile" >&2
      return 1 ;;
  esac
  bash "$here/fleet_env.sh" "$robot" >/dev/null || return 1

  # 2. Apply.
  if [ "$profile" = laptop ]; then
    # shellcheck source=scripts/ros_local_env.sh
    source "$here/ros_local_env.sh" || return 1
  else
    case "$-" in *u*) had_u=1; set +u ;; esac
    # shellcheck disable=SC1091
    source /opt/ros/jazzy/setup.bash
    if [ "$had_u" -eq 1 ]; then set -u; fi
    export RMW_IMPLEMENTATION="$rmw"
    unset ROS_LOCALHOST_ONLY CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE
  fi
  # shellcheck source=scripts/fleet_env.sh
  if ! source "$here/fleet_env.sh" "$robot" 2>/dev/null; then
    echo "ros_env: scripts/fleet_env.sh refused $robot after its dry run passed" >&2
    return 1
  fi
  pin="no loopback pin"
  if [ -n "${CYCLONEDDS_URI-}" ]; then pin="loopback pin: CYCLONEDDS_URI"; fi
  echo "ros_env: HIVE_FLEET=$profile robot=$robot RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION-unset}" \
    "ROS_DOMAIN_ID=${ROS_DOMAIN_ID-unset} ROS_AUTOMATIC_DISCOVERY_RANGE=${ROS_AUTOMATIC_DISCOVERY_RANGE-unset}" \
    "ROS_STATIC_PEERS=${ROS_STATIC_PEERS-unset} ($pin)" >&2
  [ "$mode" = exec ] || return 0

  # 3. Executed: the environment as env(1) arguments.
  for name in RMW_IMPLEMENTATION ROS_DOMAIN_ID ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS ROS_LOCALHOST_ONLY \
              CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE; do
    if [ -z "${!name+set}" ]; then
      unsets+=("--unset=$name")
    elif [[ "${!name}" == *$'\n'* ]]; then
      echo "ros_env: refusing to print $name: it holds a newline" >&2
      return 1
    else
      sets+=("$name=${!name}")
    fi
  done
  printf '%s\n' ${unsets[@]+"${unsets[@]}"} ${sets[@]+"${sets[@]}"}
}

if (return 0 2>/dev/null); then
  # Sourced. Calling the function as the left side of && keeps a caller's set -e from
  # aborting inside it; no helper variable or function is left behind in the caller's shell.
  __hive_ros_env source "$@" && { unset -f __hive_ros_env; return 0; }
  case "$?" in
    2) unset -f __hive_ros_env; return 2 ;;
    *) unset -f __hive_ros_env; return 1 ;;
  esac
fi

__hive_ros_env exec "$@"
exit "$?"
