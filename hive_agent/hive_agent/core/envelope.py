"""hive.task-envelope.v1 as an ExecuteSkill goal carries it in envelope_json, parsed and checked.

The shape is Hive's TaskEnvelope (hive backend/hive_exec/contracts.py:257-267, extra fields forbidden): every
field present, revision an int, params a JSON object, 0 < timeout_s <= 600. The skill name is not checked against
Hive's SkillKind here: which skills exist is the body's business (acceptance.decide)."""
import json
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

TASK_ENVELOPE_SCHEMA = "hive.task-envelope.v1"
_TEXT_FIELDS = ("run_id", "mission_id", "task_id", "attempt_id", "robot_id", "skill")
FIELDS = ("schema_version", "run_id", "mission_id", "revision", "task_id", "attempt_id", "robot_id", "skill",
          "params", "timeout_s")
TIMEOUT_MAX_S = 600.0


class EnvelopeError(ValueError):
    """envelope_json that is not a hive.task-envelope.v1 object; the message says what is wrong."""


@dataclass(frozen=True)
class Envelope:
    run_id: str
    mission_id: str
    revision: int
    task_id: str
    attempt_id: str
    robot_id: str
    skill: str
    params: Mapping
    timeout_s: float


def _reject_constant(name):
    raise ValueError(f"{name} is not a JSON number")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_envelope(text):
    """The Envelope of envelope_json text. Raises EnvelopeError."""
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except (TypeError, ValueError):
        raise EnvelopeError("envelope_json is not JSON") from None
    if not isinstance(data, dict):
        raise EnvelopeError("envelope_json must be a JSON object")
    unknown = sorted(set(data) - set(FIELDS))
    if unknown:
        raise EnvelopeError(f"envelope has unknown field {unknown[0]}")
    missing = [name for name in FIELDS if name not in data]
    if missing:
        raise EnvelopeError(f"envelope is missing {missing[0]}")
    if data["schema_version"] != TASK_ENVELOPE_SCHEMA:
        raise EnvelopeError(f"envelope schema_version must be {TASK_ENVELOPE_SCHEMA}, got {data['schema_version']!r}")
    for name in _TEXT_FIELDS:
        if not isinstance(data[name], str):
            raise EnvelopeError(f"envelope {name} must be a string")
    revision = data["revision"]
    if isinstance(revision, bool) or not isinstance(revision, int):
        raise EnvelopeError("envelope revision must be an integer")
    if not isinstance(data["params"], dict):
        raise EnvelopeError("envelope params must be a JSON object")
    timeout = data["timeout_s"]
    if not (_is_number(timeout) and 0 < timeout <= TIMEOUT_MAX_S):
        raise EnvelopeError(f"envelope timeout_s must be a number in (0, {TIMEOUT_MAX_S:g}]")
    return Envelope(run_id=data["run_id"], mission_id=data["mission_id"], revision=revision, task_id=data["task_id"],
                    attempt_id=data["attempt_id"], robot_id=data["robot_id"], skill=data["skill"],
                    params=MappingProxyType(dict(data["params"])), timeout_s=float(timeout))
