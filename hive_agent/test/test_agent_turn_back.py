"""The user at the real camera car, B4 desktop gate 2026-12-05: in a small field a scan's turn left the car facing the
white foam wall (no floor fit, the odometry lost) and it stayed stuck. Two ways out, the user's:

- turned into a wall, it turns back the way it came: the turn that undoes its last turn runs with neither the floor
  nor the odometry (the behaviour times it when the odometry is lost); a turn back is never undone in its turn;
- it backs up into ground it remembers free: with the odometry's pose, its rear (body.length_m behind the camera)
  may move back over cells a look saw, keeping half its width plus depth_bumper.margin_m from every obstacle return
  any look found."""
import asyncio
import json
from types import SimpleNamespace

from agent_fakes import limits, perception_doc, snapshot, tool_list
from hive_agent.act import behavior as behavior_port
from hive_agent.agent import fallback, safety
from hive_agent.agent.world import Pose, Snapshot, World

LIM = limits()
TOOLS = tool_list(LIM)
BODY = limits(body_length_m=0.21, body_width_m=0.167)
NO_FLOOR = "no plane within 30 deg of level below the camera holds 0.15 of the points below it"


def wall(vo_ok=True):
    doc = perception_doc(2.0)
    doc["floor"], doc["free"] = {"ok": False, "why": NO_FLOOR}, {"measured": False, "why": NO_FLOOR}
    return Snapshot(0.0, doc, 0.1, {"behavior": None}, Pose(0.0, 0.0, 0.0) if vo_ok else None, vo_ok, "idle")


def turned_world(deg=45.0, back=False):
    w = World(cell_m=LIM.cell_m)
    w.at(Pose(0.0, 0.0, 0.0), 0)
    w.last_turn = {"deg": deg, "back": back}
    return w


def check(name, args, snap, world, lim=LIM):
    return safety.check(name, args, TOOLS, snap, world, lim, 0.0)


def code(r):
    return None if r is None else r.code


def test_turned_into_a_wall_the_turn_back_runs_blind_and_without_odometry():
    for snap in (wall(), wall(vo_ok=False)):
        assert check("turn", {"deg": -45.0}, snap, turned_world()) is None
        r = check("turn", {"deg": 30.0}, snap, turned_world())
        assert code(r) in ("vo_not_ok", "front_blind") and "turn deg=-45" in r.message, r
    assert code(check("drive", {"m": 0.1}, wall(vo_ok=False), turned_world())) == "vo_not_ok"


def test_a_turn_back_is_not_undone_and_a_tiny_turn_has_none():
    assert code(check("turn", {"deg": 45.0}, wall(vo_ok=False), turned_world(deg=-45.0, back=True))) == "vo_not_ok"
    assert safety.turn_back_deg(turned_world(deg=-45.0, back=True), LIM) is None
    assert safety.turn_back_deg(turned_world(deg=LIM.turn_tol_deg / 2), LIM) is None
    assert safety.turn_back_deg(turned_world(deg=30.0), LIM) == -30.0


def test_the_fallback_turns_back_first():
    assert fallback.next_call(turned_world(), wall(vo_ok=False), LIM) == ("turn", {"deg": -45.0})


def test_the_turn_back_asks_the_behaviour_to_turn_blind():
    calls = []

    class Car:
        async def service(self, name, mtype, payload):
            calls.append(payload)
            return SimpleNamespace(success=True, response={"ok": True, "result_json": json.dumps({"id": "b1"})})

    asyncio.run(behavior_port.start(Car(), "turn", -45.0, extra={"blind_ok": True}))
    asyncio.run(behavior_port.start(Car(), "turn", 10.0))
    assert json.loads(calls[0]["args_json"]) == {"deg": -45.0, "blind_ok": True}
    assert json.loads(calls[1]["args_json"]) == {"deg": 10.0}


def seen_world(behind_m=0.8, hit=None):
    """At (1, 0) facing +x; cells from 1 - behind_m to 1 seen by earlier looks; hit: an obstacle return (x, y)."""
    w = World(cell_m=LIM.cell_m)
    w.at(Pose(1.0, 0.0, 0.0), 0)
    x = 1.0 - behind_m
    while x <= 1.0:
        for y in (-0.15, 0.0, 0.15):
            w.seen.add(w.cell(Pose(x, y, 0.0)))
        x += 0.05
    if hit is not None:
        w.hits.add(w.cell(Pose(hit[0], hit[1], 0.0)))
        w.hit_points.append(hit)
    return w


def test_an_open_view_with_unseen_ground_behind_gives_no_reverse():
    assert code(check("drive", {"m": -0.2}, snapshot(pose=Pose(1.0, 0.0, 0.0)), seen_world(behind_m=0.1), BODY)) \
        == "blind_reverse"


def test_it_backs_up_into_ground_it_saw_free():
    w = seen_world()
    snap = snapshot(pose=Pose(1.0, 0.0, 0.0))
    room = safety.seen_back_m(snap, w, BODY)
    assert 0.3 <= room <= 1.0 - 0.21, room          # the seen cells (0.25 m) reach x = 0
    assert check("drive", {"m": -0.3}, snap, w, BODY) is None
    assert code(check("drive", {"m": -round(room + 0.1, 2)}, snap, w, BODY)) == "blind_reverse"


def test_an_obstacle_it_saw_behind_ends_the_reverse_short_of_it():
    w = seen_world(hit=(0.45, 0.0))         # 0.55 m behind the camera, 0.34 m behind the rear
    snap = snapshot(pose=Pose(1.0, 0.0, 0.0))
    room = safety.seen_back_m(snap, w, BODY)
    assert room <= 0.34 - BODY.body_width_m / 2 - BODY.margin_m + 0.02, room
    assert code(check("drive", {"m": -0.3}, snap, w, BODY)) == "blind_reverse"


def test_without_odometry_or_the_body_size_no_remembered_reverse():
    w = seen_world()
    assert safety.seen_back_m(snapshot(pose=Pose(1.0, 0.0, 0.0)), w, LIM) == 0.0     # body size unknown
    lost = Snapshot(0.0, perception_doc(2.0), 0.1, {"behavior": None}, None, False, "idle")
    assert safety.seen_back_m(lost, w, BODY) == 0.0
