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
#
# Interface: loopback, pinned, with datagrams of at most 1400 B. After a WSL restart on 2026-11-22
# CycloneDDS chose eth1 (the mirrored host address) for LOCALHOST discovery; a datagram from that address
# to 127.0.0.1 is lost, so two local processes never discovered each other in any domain. Pinning
# 127.0.0.1 matches what LOCALHOST means. On that loopback every UDP datagram above 1472 B is lost (lo
# says mtu 65536), so a sample bigger than that arrived only through reliable retransmits (0.2-0.5 s
# late, in bursts: SLAM dropped every scan) or never (best effort). 1400 B keeps each one under the
# limit. See KNOWN_FLAKES.md and DECISIONS.md (A6).
__hive_nounset=0
case "$-" in *u*) __hive_nounset=1; set +u ;; esac
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
[ "$__hive_nounset" -eq 1 ] && set -u
unset __hive_nounset
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset ROS_STATIC_PEERS ROS_LOCALHOST_ONLY ROS_DOMAIN_ID FASTRTPS_DEFAULT_PROFILES_FILE
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface address="127.0.0.1"/></Interfaces><MaxMessageSize>1400B</MaxMessageSize></General></Domain></CycloneDDS>'
