"""ros_gz_bridge parameter_bridge config (a YAML list of topic mappings) -> gzbridge.* facts, method yaml.

A YAML file is a bridge config when its text names ros_topic_name or gz_topic_name; any other YAML gives no facts.
Parsed with PyYAML's safe composer, which keeps the line of every node (comments are not nodes, so a commented-out
entry is not a fact). Nothing is run.

    gzbridge.<file stem>.<ros topic>.topic          ros_topic_name (or topic_name: the same name on both sides)
    gzbridge.<file stem>.<ros topic>.<field>        every other scalar field of the entry, as written:
                                                    gz_topic_name, ros_type_name, gz_type_name, direction, lazy, ...
"""
import math
from pathlib import PurePosixPath

import yaml

from .errors import ExtractError
from .facts import make_fact

MARKERS = ("ros_topic_name", "gz_topic_name")
_NAME_FIELDS = ("ros_topic_name", "topic_name")


def _scalar(loader, node):
    """The scalar as YAML types it (str, int, float, bool); null -> None; anything else (a date, inf) -> its text."""
    value = loader.construct_object(node, deep=True)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    return value if isinstance(value, float) and math.isfinite(value) else node.value


def _lines(node):
    start = node.start_mark.line + 1
    end = node.end_mark.line + 1 if node.end_mark.column else node.end_mark.line
    return start, max(start, end)


def extract_bridge_yaml(text, path):
    """Facts of one bridge config, [] for a YAML file that is not one. Raises ExtractError when a bridge config does
    not parse, is not a list of mappings, or has an entry without a topic name."""
    if not any(marker in text for marker in MARKERS):
        return []
    loader = yaml.SafeLoader(text)
    try:
        return _facts(loader, path)
    finally:
        loader.dispose()


def _facts(loader, path):
    try:
        root = loader.get_single_node()
    except yaml.YAMLError as exc:
        raise ExtractError(f"YAML does not parse: {' '.join(str(exc).split())}") from exc
    if not isinstance(root, yaml.SequenceNode) or not all(isinstance(n, yaml.MappingNode) for n in root.value):
        raise ExtractError("not a ros_gz_bridge config: the top level must be a list of mappings")
    stem = PurePosixPath(path).name.rsplit(".", 1)[0]
    facts = []
    for entry in root.value:
        fields = {key.value: node for key, node in entry.value
                  if isinstance(key, yaml.ScalarNode) and isinstance(node, yaml.ScalarNode)}
        name_field = next((f for f in _NAME_FIELDS if f in fields), None)
        if name_field is None:
            raise ExtractError(f"entry at line {entry.start_mark.line + 1} has no ros_topic_name or topic_name")
        topic = fields[name_field].value
        for field, node in fields.items():
            value = _scalar(loader, node)
            if value is None:  # an explicit null states nothing
                continue
            label = "topic" if field == name_field else field
            facts.append(make_fact(f"gzbridge.{stem}.{topic}.{label}", value, "declared", path, _lines(node), "yaml"))
    return facts
