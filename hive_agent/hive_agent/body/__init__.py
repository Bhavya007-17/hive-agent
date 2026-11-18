"""Robot bodies (hive.body.v1): the strict schema, overlays per profile, primitive bindings, skill readiness.

    from hive_agent.body import load_body, BodyLoadError, LoadedBody, PRIMITIVES
    lb = load_body(robots_dir, robot_id, "laptop" | "desktop")

schema.py holds the file format, loader.py the overlay rules and LoadedBody. No robot is named here: everything
a robot is comes from its files.
"""
from .loader import PROFILES, BodyLoadError, LoadedBody, file_name, load_body, normalized_yaml, read_file
from .schema import (
    AGENTICROS_CAPABILITIES, EVIDENCE_CLASSES, FACT_TYPES, PRIMITIVE_BINDINGS, PRIMITIVES, Body, Evidence, Fact,
    fact_keys, flatten, validate_file,
)

__all__ = [
    "AGENTICROS_CAPABILITIES", "EVIDENCE_CLASSES", "FACT_TYPES", "PRIMITIVE_BINDINGS", "PRIMITIVES", "PROFILES", "Body",
    "BodyLoadError", "Evidence", "Fact", "LoadedBody", "fact_keys", "file_name", "flatten", "load_body",
    "normalized_yaml", "read_file", "validate_file",
]
