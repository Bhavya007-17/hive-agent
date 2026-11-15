# ROS environment for local, single-machine work (emulated cars). Sourced by other scripts; not executed.
# Sets no ROS_DOMAIN_ID: the caller picks the domain per command.
#
# Interactive shells on the laptop carry ROS_DOMAIN_ID=42 and another workspace from ~/.bashrc, so
# nothing here relies on the caller's environment.
#
# RMW: CycloneDDS. On the laptop (WSL2, mirrored networking) Fast DDS discovery between two local
# processes stopped working on 2026-11-14 while CycloneDDS kept working in the same minute; see
# KNOWN_FLAKES.md and DECISIONS.md (A0E). Everything that must talk to an emulated car sources this
# file, so both ends always use the same RMW.
__hive_nounset=0
case "$-" in *u*) __hive_nounset=1; set +u ;; esac
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
[ "$__hive_nounset" -eq 1 ] && set -u
unset __hive_nounset
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset ROS_STATIC_PEERS ROS_LOCALHOST_ONLY ROS_DOMAIN_ID CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE
