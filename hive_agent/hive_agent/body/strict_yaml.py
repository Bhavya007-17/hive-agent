"""Strict YAML loading for body files (PyYAML only): duplicate keys are refused.

yaml.safe_load silently keeps the last of two equal keys, so a fact written twice would pass unseen.
load_yaml_strict refuses duplicate keys (merge keys `<<` excepted) and otherwise behaves like yaml.safe_load.
A copy of scripts/strict_yaml.py: the agent core never imports scripts/.
"""
from pathlib import Path

import yaml

_MERGE_TAG = "tag:yaml.org,2002:merge"


class StrictYamlError(Exception):
    """A YAML file that cannot be read, does not parse, or repeats a key."""


def _first_duplicate_key(root):
    """The first duplicate scalar key node in a composed YAML node tree, else None (no objects are built)."""
    stack, visited = [root], set()
    while stack:
        node = stack.pop()
        if node is None or id(node) in visited:
            continue
        visited.add(id(node))
        if isinstance(node, yaml.MappingNode):
            seen = set()
            for key_node, value_node in node.value:
                if isinstance(key_node, yaml.ScalarNode) and key_node.tag != _MERGE_TAG:
                    ident = (key_node.tag, key_node.value)
                    if ident in seen:
                        return key_node
                    seen.add(ident)
                stack += [key_node, value_node]
        elif isinstance(node, yaml.SequenceNode):
            stack += node.value
    return None


def load_yaml_strict(path):
    """Parse one YAML file with yaml.safe_load; duplicate keys refused. Raises StrictYamlError."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise StrictYamlError(f"cannot read {path}: {getattr(exc, 'strerror', None) or exc}") from exc
    try:
        duplicate = _first_duplicate_key(yaml.compose(text, Loader=yaml.SafeLoader))
        if duplicate is not None:
            line = duplicate.start_mark.line + 1
            raise StrictYamlError(f"invalid YAML in {path.name}: duplicate key {duplicate.value!r} at line {line}")
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        detail = " ".join(str(exc).split())
        raise StrictYamlError(f"invalid YAML in {path.name}: {detail}") from exc
