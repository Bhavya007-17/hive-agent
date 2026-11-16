#!/usr/bin/env python3
"""Graph probe: the topics of one ROS domain, seen from a node of its own (rclpy, no ros2 daemon).

    python3 scripts/graph_probe.py <domain_id> [--wait S]

Joins the domain with its own rclpy Context, waits S seconds for discovery (default 2) and prints one
header line starting with '#', then one line per topic that has an endpoint besides the probe itself:

    <topic> [<types>] pubs=<n> subs=<n> pub_nodes=<nodes or -> sub_nodes=<nodes or ->

The caller sets the ROS environment (RMW, discovery range); on the laptop: source scripts/ros_local_env.sh.
An empty answer only means "nothing there" after the same command has shown a topic that is known to
exist (positive control).

Exit status: 0 the query ran (even when it found nothing), 2 usage error or the query could not run.
"""
import argparse
import os
import sys
import time
from dataclasses import dataclass

DOMAIN_ID_MAX = 232
DEFAULT_WAIT_S = 2.0


@dataclass(frozen=True)
class TopicRow:
    """One topic: its types and the full names of the nodes that publish / subscribe (sorted)."""

    name: str
    types: tuple
    publishers: tuple
    subscribers: tuple


def full_name(namespace, name):
    return f"{namespace.rstrip('/')}/{name}"


def rows_from_graph(topics, publishers, subscribers, own):
    """TopicRows from raw graph readings, sorted by topic name.

    topics: [(name, [types])]; publishers / subscribers: {name: [(node namespace, node name)]}; `own` is
    the probe's (namespace, name): its endpoints are left out, and so is a topic nobody else is on.
    """
    rows = []
    for name, types in topics:
        pubs = sorted(full_name(*node) for node in publishers.get(name, ()) if tuple(node) != tuple(own))
        subs = sorted(full_name(*node) for node in subscribers.get(name, ()) if tuple(node) != tuple(own))
        if pubs or subs:
            rows.append(TopicRow(name, tuple(sorted(types)), tuple(pubs), tuple(subs)))
    return sorted(rows, key=lambda row: row.name)


def format_row(row):
    def nodes(names):
        return ",".join(names) if names else "-"

    return (f"{row.name} [{','.join(row.types)}] pubs={len(row.publishers)} subs={len(row.subscribers)} "
            f"pub_nodes={nodes(row.publishers)} sub_nodes={nodes(row.subscribers)}")


def format_report(domain_id, wait_s, rows):
    """The lines graph_probe prints: the '#' header, then one line per row."""
    header = (f"# graph_probe: domain {domain_id}: {len(rows)} topics with endpoints after {wait_s:g} s of "
              "discovery (the probe's own node is left out)")
    return [header] + [format_row(row) for row in rows]


def probe(domain_id, wait_s):
    """The TopicRows of one domain. Needs rclpy; raises whatever ROS raises when the query cannot run."""
    import rclpy
    from rclpy.context import Context

    context = Context()
    rclpy.init(context=context, domain_id=domain_id, args=[])
    try:
        node = rclpy.create_node(f"graph_probe_{os.getpid()}", context=context, enable_rosout=False,
                                 start_parameter_services=False)
        time.sleep(wait_s)
        topics = node.get_topic_names_and_types()
        publishers = {name: [(info.node_namespace, info.node_name)
                             for info in node.get_publishers_info_by_topic(name)] for name, _ in topics}
        subscribers = {name: [(info.node_namespace, info.node_name)
                              for info in node.get_subscriptions_info_by_topic(name)] for name, _ in topics}
        rows = rows_from_graph(topics, publishers, subscribers, (node.get_namespace(), node.get_name()))
        node.destroy_node()
        return rows
    finally:
        context.try_shutdown()


def _domain_id(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"domain_id must be an integer, got {text!r}") from None
    if not 0 <= value <= DOMAIN_ID_MAX:
        raise argparse.ArgumentTypeError(f"domain_id must be 0..{DOMAIN_ID_MAX}, got {value}")
    return value


def _wait_s(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--wait must be a number of seconds, got {text!r}") from None
    if not 0 <= value <= 60:
        raise argparse.ArgumentTypeError(f"--wait must be 0..60 seconds, got {text}")
    return value


def main(argv=None, probe_domain=probe):
    parser = argparse.ArgumentParser(prog="graph_probe.py", description="List the topics of one ROS domain.")
    parser.add_argument("domain_id", type=_domain_id, help="ROS domain id to join")
    parser.add_argument("--wait", type=_wait_s, default=DEFAULT_WAIT_S, metavar="S",
                        help=f"seconds of discovery before reading the graph (default {DEFAULT_WAIT_S:g})")
    args = parser.parse_args(argv)
    try:
        rows = probe_domain(args.domain_id, args.wait)
    except Exception as exc:  # noqa: BLE001 - any ROS failure means "could not run", never "empty"
        print(f"graph_probe.py: cannot query domain {args.domain_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print("\n".join(format_report(args.domain_id, args.wait, rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
