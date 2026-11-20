"""The scan classifier on RECORDED scans (self-check item a): 5 empty-corridor scans and 5 scans with an obstacle in
the corridor, recorded from the laptop emulator (EMULATED, not hardware) by `scripts/a4_checks.py record-scans`
with the route entry they were taken against. Thresholds: the real laptop arena's perception section."""
import json
from pathlib import Path

import pytest
import yaml

from hive_agent.skills import scan_classify as sc
from hive_agent.teach import model

REPO = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).resolve().parent / "data" / "a4_recorded_scans.json"


@pytest.fixture(scope="module")
def recorded():
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert doc["profile"] == "laptop" and "EMULATED" in doc["note"]
    arena = yaml.safe_load((REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8"))
    params = model.parse_perception(arena["perception"]).scan_route
    return doc, model.RouteTeach.model_validate(doc["route"]), params


def test_recorded_clear_scans_are_clear(recorded):
    doc, route, params = recorded
    v = sc.classify(doc["clear"], route, params)
    assert v.status == "clear", v
    assert v.votes < params.blocked_votes


def test_recorded_blocked_scans_are_blocked(recorded):
    doc, route, params = recorded
    v = sc.classify(doc["blocked"], route, params)
    assert v.status == "blocked", v
    assert v.votes >= params.blocked_votes


def test_two_blocked_scans_among_clear_ones_stay_clear(recorded):
    doc, route, params = recorded
    mixed = doc["blocked"][:params.blocked_votes - 1] + doc["clear"][params.blocked_votes - 1:]
    v = sc.classify(_restamp(mixed), route, params)
    assert v.status == "clear", v


def test_a_recorded_scan_repeated_is_stale_not_clear(recorded):
    doc, route, params = recorded
    v = sc.classify([doc["clear"][0]] * params.scans, route, params)
    assert v.status == "unknown" and "stale" in v.reason


def test_recorded_scans_blind_in_the_region_are_unknown(recorded):
    doc, route, params = recorded
    blind = []
    for m in doc["clear"]:
        ranges = list(m["ranges"])
        for i in route.beams:
            ranges[i] = None
        blind.append(dict(m, ranges=ranges))
    assert sc.classify(blind, route, params).status == "unknown"


def _restamp(messages):
    """The same scans with strictly increasing stamps (1 s apart), in order."""
    out = []
    for k, m in enumerate(messages):
        header = dict(m["header"], stamp={"sec": 1000 + k, "nanosec": 0})
        out.append(dict(m, header=header))
    return out
