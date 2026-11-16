#!/usr/bin/env python3
"""Strict YAML loading for the repo's data files (stdlib + PyYAML only).

yaml.safe_load silently keeps the last of two equal keys, so a typo'd second `domain_id:` or a
fact written twice would pass unseen. load_yaml_strict refuses duplicate keys (merge keys `<<`
excepted) and otherwise behaves like yaml.safe_load. Used by fleet.py, body.py and arena.py.

    from strict_yaml import StrictYamlError, load_yaml_strict
    python3 scripts/strict_yaml.py <file>...     check files: one OK / FAIL line each

Exit status: 0 ok, 1 refused / invalid, 2 usage error.
"""
import argparse
import sys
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


def main(argv=None):
    parser = argparse.ArgumentParser(prog="strict_yaml.py", description="Refuse YAML files with duplicate keys.")
    parser.add_argument("files", nargs="+", help="YAML files to check")
    args = parser.parse_args(argv)
    failed = 0
    for name in args.files:
        try:
            load_yaml_strict(name)
        except StrictYamlError as exc:
            print(f"FAIL  {name}: {exc}")
            failed += 1
            continue
        print(f"OK    {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
