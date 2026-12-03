"""pick_object(object_id) and place_object(object_id, location_id) of a gripper car (A11). The gripper has no sensor:
a verification source's camera (body.verification_sources, read through its read-only peer session) and that
camera's floor homography (teach.floors.<source>) locate the object in arena coordinates, the car drives on its
tracked pose (A10), and two independent witnesses judge: the camera (the object moved with the jaw, or stayed where
it was let go) and the tracker (the car moved back as commanded). Anything they cannot show is uncertain, never
succeeded: a close command that went out is no evidence of a grasp.

pick precheck   not holding (the carried belief); located (the location belief) at a place taught for this robot
                whose area the source's camera sees (teach.areas.<location>.<source>) with a floor teach of that
                camera; the object id names an inspect_area label (label or label_<n>); the body knows its gripper,
                jaw, actuation and deadband facts (never a default number) and has the primitives; no observer
                lease; localization ok in the place's epoch. Cached state only: whether the object is there, and
                whether its pre-grasp pose is free on the static map, are the attempt's first plans.
pick attempt    locate: a peer snapshot; a blob of the label already at the jaw refuses (GRASP_UNCONFIRMED, nothing
                moved); exactly one blob of the label in the area polygon (none object_not_present, more
                ambiguous_object); H of its contact pixel is its spot. side: the two approaches across the camera's
                line of sight (approach_sides), a path_check of each side's pre-grasp and back-off poses, the
                shortest passing side (none: NO_PATH). go: path_check + nav_goal to the pre-grasp pose, the tracked
                pose (mean of pose_reads) within arrival_xy_m (else NOT_ARRIVED). re-observe: exactly one blob in the
                polygon, within jaw_radius_m of the spot (the spot becomes that blob's; else object_not_present).
                face: turns in place at the guard's floor rate until the bearing error is within heading_tol_rad
                (max_turns, the achieved / commanded ratio learned per turn); every turn first needs the object clear
                of the finger tips: its centre at least jaw_half_width_m outside the circle the tips sweep about the
                turn centre, radius hypot(jaw_x_max_m, jaw_half_width_m) (else NOT_ARRIVED with no turn: the spot
                may be stale after a contact, the next attempt locates the object again); the object within
                max_final_m ahead of the jaw centre and jaw_half_width_m across (else NOT_ARRIVED). final: gripper
                open, wait actuation_s, straight moves at the floor speed until the jaw centre is within final_tol_m
                of the spot (max_moves).
                Effect: mark_effect, close, wait actuation_s; back off backoff_m closed loop on the tracked pose
                (max_moves, the moves' commanded total at most TRAVEL_CAP x backoff_m); a peer snapshot; held_verdict.
                Every pose read re-checks localization (ok, the place's epoch). A back-off move the tracker
                dropped (re-acquired unconfirmed) gets one confirm drive backward, on top of the travel cap
                (docs/TRACKING.md, Confirmation).
pick outcome    held: succeeded {object_id, held: true, location_id} and the carried belief; missed (the blob still
                at its spot): failed grasp_missed; anything else after the effect (camera stale, frozen, unusable,
                occluded or ambiguous, tracker lost, the car not backed off): uncertain GRASP_UNCONFIRMED. Before
                the effect a step's failure is failed with its code.
place           precheck: holding object_id at location_id (the beliefs), the location's area on the source's
                camera with its floor teach (else place_unverifiable), the place taught, lease, localization.
                attempt: the tracked pose within place.arrival_xy_m of the taught pose (else wrong_location, nothing
                opens), a peer snapshot before, mark_effect, open, wait, back off, a peer snapshot,
                release_verdict: released -> succeeded {object_id, released: true, location_id} with an object_seen
                observation, the carried belief cleared; anything else after the effect uncertain
                release_unconfirmed. The fleet report's place_locations lists only places it can verify."""
import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np

from hive_agent.act.agenticros import COMMAND_EXPIRED, SERVICE_UNAVAILABLE
from hive_agent.core.health import UNCONFIRMED, localization_of, track_state_of
from hive_agent.core.outcome import Outcome
from hive_agent.teach import model as teach_model

from . import camera_pose, reading, step_plan as sp, vision
from .base import (GRIPPER_FACTS, IMAGE_UNUSABLE, LOCALIZATION_INVALID, NAV_CANCELED, NAV_FAILED, NO_PATH,
                   NOT_ARRIVED, OBSERVER_LEASE, PLACE_NOT_TAUGHT, ROUTE_BLOCKED, SENSOR_STALE, UNREACHABLE, AttemptLog,
                   RecordingClient, Run, Skill, StepFailure, _failed, fresh_timeout_ms, lease_problem, plan_seconds,
                   run_primitive)
from .floor import to_floor
from .map_area import _known_number
from .navigate import (CONFIRM_READY, CONFIRM_WAIT_MS, CONFIRMED, GUARD_READY_WAIT_MS, LOCALIZATION, POSE, TRACK,
                       NavigateTo, _is_id, _localization_problem, _track_text)

# verdicts
HELD, MISSED, UNKNOWN, RELEASED = "held", "missed", "unknown", "released"
# codes (Hive's fake_world / validator spell them so)
ALREADY_HOLDING = "already_holding"
NOT_HOLDING = "not_holding"
WRONG_LOCATION = "wrong_location"
PLACE_UNVERIFIABLE = "place_unverifiable"
GRASP_MISSED = "grasp_missed"
GRASP_UNCONFIRMED = "GRASP_UNCONFIRMED"
RELEASE_UNCONFIRMED = "release_unconfirmed"
OBJECT_NOT_PRESENT = "object_not_present"
AMBIGUOUS_OBJECT = "ambiguous_object"

MOVED_FRACTION = teach_model.MOVED_FRACTION
CAMERA = "camera"  # the verification source's sensor kind a pick or place is seen by
JAW_FACTS = ("gripper.jaw_x_min_m", "gripper.jaw_x_max_m", "gripper.jaw_half_width_m", "gripper.actuation_s")
STRAIGHT_FACTS = ("deadband.v_start_mps", "deadband.wheel_start_mps")
TURN_FACTS = ("deadband.w_start_radps", "drive.wheel_base_m")
PICK_PRIMITIVES = ("check_fresh", "read", "nav_goal", "path_check", "timed_move", "gripper_set", "wait")
PLACE_PRIMITIVES = ("check_fresh", "read", "timed_move", "gripper_set", "wait")
MIN_MOVE_S = 0.05     # the shortest timed move sent
RATIO_RANGE = (0.5, 2.0)  # the learned achieved / commanded ratio of a move is held inside this range
TRAVEL_CAP = 2.0      # a closed-loop move phase commands at most TRAVEL_CAP x its planned distance in total
# (a back-off's one confirm drive comes on top: _Attempt._drive)
# a back-off move the tracker dropped (a lost or ambiguous scan, re-acquired unconfirmed): the confirm drive waits for
# the localizer to judge that move first, else its command extends that episode and never confirms. The localizer
# judges end_gap_s (0.25) + settle_s (0.5) + 3 track centres after the last command: about 1.2 s at the emulated
# lidar's 7.2 Hz (gated run 8: 1.08 s); the move's own settle (0.2 s) comes before this wait
JUDGED_WAIT_S = 1.5
_SIDE_REJECT = frozenset({NO_PATH, UNREACHABLE})  # a path_check answer that rules a side out (others end the attempt)


# ------------------------------------------------------------------ pure: labels, verifiers, geometry
def label_of(object_id, labels):
    """The inspect_area label an object id names: the longest label L with object_id == L or L_<n>, else None."""
    if not isinstance(object_id, str):
        return None
    hits = [label for label in labels
            if object_id == label or re.fullmatch(re.escape(label) + r"_\d+", object_id)]
    return max(hits, key=len) if hits else None


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _jaw(pose, jaw_c):
    x, y, yaw = pose
    return x + jaw_c * math.cos(yaw), y + jaw_c * math.sin(yaw)


def _car_frame(pose, xy):
    """(ahead, across) of floor point xy in the car frame of pose."""
    x, y, yaw = pose
    dx, dy = xy[0] - x, xy[1] - y
    return dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)


def held_verdict(blobs, jaw, spot, back_m, backoff_m, jaw_radius_m):
    """(HELD | MISSED | UNKNOWN, why) of a pick from the floor points of the label's blobs after the back-off. jaw: the
    jaw centre on the tracked pose now; spot: the object's floor point before the grasp; back_m: how far the tracker
    shows the car backed off (None: unknown). Held needs both witnesses: the tracker (back_m and the jaw's distance
    from the spot at least MOVED_FRACTION x backoff_m) and the camera (exactly one blob within jaw_radius_m of the
    jaw, none at the spot, the blob that far from the spot). A blob at the spot and none at the jaw is missed."""
    need = MOVED_FRACTION * backoff_m
    if back_m is None or back_m < need:
        shown = "unknown" if back_m is None else f"{back_m:.3f} m"
        return UNKNOWN, f"the tracker shows the car backed off {shown}, under {need:.3f} m: no witness of the carry"
    gap = _dist(jaw, spot)
    if gap < need:
        return UNKNOWN, (f"the jaw is {gap:.3f} m from the object's spot on the tracked pose, under {need:.3f} m: "
                         f"the car did not carry it far enough to tell")
    if not blobs:
        return UNKNOWN, "no blob of the label in the frame: occluded or out of view"
    at_jaw = [b for b in blobs if _dist(b, jaw) <= jaw_radius_m]
    at_spot = [b for b in blobs if _dist(b, spot) <= jaw_radius_m]
    if at_spot and not at_jaw:
        return MISSED, f"{len(at_spot)} blob still at the object's spot and none at the jaw: the grasp missed"
    if at_spot:
        return UNKNOWN, "one blob at the jaw and one still at the object's spot: which one is the object?"
    if len(at_jaw) > 1:
        return UNKNOWN, f"{len(at_jaw)} blobs at the jaw: which one is the object?"
    if not at_jaw:
        return UNKNOWN, (f"{len(blobs)} blob(s), neither at the jaw nor at the spot (within {jaw_radius_m:g} m): no "
                         f"evidence either way")
    moved = _dist(at_jaw[0], spot)
    if moved < need:
        return UNKNOWN, f"the blob at the jaw is only {moved:.3f} m from the object's spot, under {need:.3f} m"
    return HELD, (f"one blob at the jaw ({_dist(at_jaw[0], jaw):.3f} m off), {moved:.3f} m from the object's spot; the "
                  f"car backed off {back_m:.3f} m")


def pick_outcome(verdict, why, object_id, location_id):
    """The pick's outcome of a held_verdict: held succeeded {object_id, held, location_id}, missed failed
    grasp_missed, anything else uncertain GRASP_UNCONFIRMED (a close command that went out is no evidence)."""
    if verdict == HELD:
        return Outcome("succeeded", {"object_id": object_id, "held": True, "location_id": location_id})
    if verdict == MISSED:
        return Outcome("failed", {}, {"code": GRASP_MISSED, "message": why})
    return Outcome("uncertain", {}, {"code": GRASP_UNCONFIRMED, "message": why})


def floor_blobs(bgr, h, inspect, label, area_polygon, polygon=None):
    """[(contact pixel, floor point or None at the horizon)] of the label's blobs in polygon (the whole frame when
    None) of a BGR frame; h: the camera's floor homography; inspect: perception.inspect_area (the label's HSV
    profile, the morphology kernel, the minimum blob size as a fraction of area_polygon, the location's polygon)."""
    height, width = bgr.shape[:2]
    whole = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    min_blob = inspect.min_blob_fraction * vision.polygon_area_px(area_polygon)
    blobs = vision.find_blobs(bgr, polygon or whole, inspect.profile_for(label), kernel_px=inspect.morph_kernel_px,
                              min_blob_px=min_blob)
    out = []
    for blob in blobs:
        xy = to_floor(h, blob.contact_px)
        out.append((list(blob.contact_px), None if xy is None else (float(xy[0]), float(xy[1]))))
    return out


def release_verdict(found, polygon, release_jaw, now_jaw, back_m, backoff_m, jaw_radius_m):
    """(RELEASED | UNKNOWN, why) of a place. found: [(contact pixel, floor point)] of the label's blobs after the
    back-off; polygon: the location's area polygon (pixels); release_jaw: the jaw centre when it opened; now_jaw: the
    jaw centre on the tracked pose now. Released needs the tracker (the car backed off at least MOVED_FRACTION x
    backoff_m, the jaw that far from the release spot) and the camera (no blob at the jaw, exactly one within
    jaw_radius_m of the release spot, its pixel inside the location's polygon)."""
    need = MOVED_FRACTION * backoff_m
    if back_m is None or back_m < need:
        shown = "unknown" if back_m is None else f"{back_m:.3f} m"
        return UNKNOWN, f"the tracker shows the car backed off {shown}, under {need:.3f} m: no witness of the release"
    gap = _dist(now_jaw, release_jaw)
    if gap < need:
        return UNKNOWN, f"the jaw is {gap:.3f} m from the release spot on the tracked pose: the car did not back off"
    if not found:
        return UNKNOWN, "no blob of the label in the frame: occluded or out of view"
    if any(_dist(xy, now_jaw) <= jaw_radius_m for _, xy in found):
        return UNKNOWN, "a blob is still at the jaw: the object may have gone back with the car"
    at_spot = [(px, xy) for px, xy in found if _dist(xy, release_jaw) <= jaw_radius_m]
    if len(at_spot) > 1:
        return UNKNOWN, f"{len(at_spot)} blobs at the release spot: which one is the object?"
    if not at_spot:
        return UNKNOWN, f"no blob at the release spot (within {jaw_radius_m:g} m): no evidence of the release"
    (px, xy), = at_spot
    if not vision.contains(polygon, px):
        return UNKNOWN, f"the blob at the release spot is outside the location's polygon (pixel {px})"
    return RELEASED, (f"one blob left at the release spot ({_dist(xy, release_jaw):.3f} m off), inside the location; "
                      f"the jaw is {gap:.3f} m away")


def approach_sides(h, block_px, image_height, block_xy, reach, back_reach):
    """The two approaches to block_xy across the camera's line of sight: [((pre x, y, yaw), (back x, y, yaw))] with
    the car facing the object along d, pre = block - reach d (the pre-grasp pose), back = block - back_reach d (where
    the back-off ends). The line of sight is the floor line of the object's image column (H of its contact pixel and
    of a pixel below it): across it the car's final move and its back-off run along the camera's precise image axis,
    and the car never stands between the camera and the object. ValueError at or above the horizon."""
    u, v = float(block_px[0]), float(block_px[1])
    p_b = to_floor(h, (u, v))
    p_n = to_floor(h, (u, max(v + 1.0, float(image_height))))
    if p_b is None or p_n is None:
        raise ValueError(f"pixel ({u:g}, {v:g}) is at or above the floor's horizon: no line of sight")
    t = np.subtract(p_n, p_b)
    norm = float(np.linalg.norm(t))
    if not norm > 1e-6:
        raise ValueError(f"pixel ({u:g}, {v:g}): the floor line of its image column is degenerate")
    tx, ty = float(t[0]) / norm, float(t[1]) / norm
    bx, by = float(block_xy[0]), float(block_xy[1])
    out = []
    for dx, dy in ((-ty, tx), (ty, -tx)):
        yaw = math.atan2(dy, dx)
        out.append(((bx - reach * dx, by - reach * dy, yaw), (bx - back_reach * dx, by - back_reach * dy, yaw)))
    return out


def _clamp(value, low, high):
    return max(low, min(high, value))


def _r(value, nd=4):
    return round(float(value), nd)


def _yaw(value):
    return _clamp(_r(value), -math.pi, math.pi)


def _learn(achieved, commanded):
    return _clamp(achieved / commanded, *RATIO_RANGE) if commanded > 0 else 1.0


# ------------------------------------------------------------------ setup: body, arena, sight
@dataclass(frozen=True)
class Setup:
    """What one attempt runs on: the pose sensors, the verification source and the body's known numbers."""
    loc: tuple
    pose: tuple
    source: str
    camera: tuple
    jaw_c: float
    jaw_half_m: float
    jaw_x_max: float  # the finger tips' reach ahead of the pose origin (gripper.jaw_x_max_m)
    actuation_s: float
    v: float
    w: float
    track: tuple = None  # the track_state sensor of a tracked body (A10), else None


@dataclass(frozen=True)
class Sight:
    """The source camera's view of a location: the area polygon (pixels) and the floor H of that camera, and the
    camera pose epoch both hold in (A13)."""
    polygon: list
    h: tuple
    width: int
    height: int
    epoch: str


def _body_setup(env, skill, primitives, turns):
    """The Setup of the body, or StepFailure(not_ready) naming what is missing. The jaw, actuation and deadband
    facts are checked here, not in the body's skill requires: unknown on a profile, the skill is not ready there."""
    facts = env.body.facts
    keys = JAW_FACTS + STRAIGHT_FACTS + (TURN_FACTS if turns else ())
    unknown = [k for k in GRIPPER_FACTS if k not in facts or not facts[k].known]
    unknown += [k for k in keys if _known_number(env, k) is None]
    if unknown:
        raise StepFailure("not_ready", f"{skill} needs {', '.join(unknown)} (unknown on profile {env.profile}): the "
                                       f"jaw places the object, the deadband sets the speeds; never a default number")
    missing = [p for p in primitives if p not in env.body.primitives]
    if missing:
        raise StepFailure("not_ready", f"{skill} needs the primitives {', '.join(missing)} (not in the body)")
    pose, loc = env.sensor(POSE), env.sensor(LOCALIZATION)
    if pose is None or loc is None:
        raise StepFailure("not_ready", f"{skill} needs a map pose: the body's localization gives no robot_pose / "
                                       f"localization")
    sources = [robot for robot, kind in getattr(env.body, "verification_sources", ()) if kind == CAMERA]
    if not sources:
        raise StepFailure("not_ready", f"{skill} needs a {CAMERA} verification source (body.verification_sources): "
                                       f"the gripper has no sensor")
    camera = env.source_sensor(sources[0], CAMERA)
    if camera is None:
        raise StepFailure("not_ready", f"{skill}: {sources[0]} has no {CAMERA} with a known topic and type on "
                                       f"profile {env.profile}")
    track = env.sensor(TRACK) if NavigateTo._tracked(env) else None
    for sensor in (pose, loc, camera) + ((track,) if track is not None else ()):
        if sensor[3] is None:
            raise StepFailure("not_ready", f"{skill} needs {sensor[0]}'s rate (unknown): no freshness bound")
    number = lambda key: _known_number(env, key)  # noqa: E731
    up = lambda value: math.ceil(value * 1e4) / 1e4  # noqa: E731  (the rounded command stays at or above the floor)
    v = up(max(number("deadband.v_start_mps"), number("deadband.wheel_start_mps")))
    v_max, w_max = float(env.body.safety["v_max_mps"]), float(env.body.safety["w_max_radps"])
    if v > v_max:
        raise StepFailure("not_ready", f"{skill}: the floor speed {v:g} m/s exceeds the body's v_max_mps {v_max:g}")
    w = 0.0
    if turns:  # the guard floors each wheel to wheel_start: a spin slower than 2 wheel_start / wheel_base is altered
        w = up(max(number("deadband.w_start_radps"),
                   2 * number("deadband.wheel_start_mps") / number("drive.wheel_base_m")))
        if w > w_max:
            raise StepFailure("not_ready", f"{skill}: the floor turn rate {w:.3f} rad/s exceeds the body's "
                                           f"w_max_radps {w_max:g}")
    jaw_c = (number("gripper.jaw_x_min_m") + number("gripper.jaw_x_max_m")) / 2
    return Setup(loc, pose, sources[0], camera, jaw_c, number("gripper.jaw_half_width_m"),
                 number("gripper.jaw_x_max_m"), number("gripper.actuation_s"), v, w, track)


def _policy(env, view, section):
    policy = getattr(view.perception, section)
    if policy is None:
        raise StepFailure("not_ready", f"arena.{env.profile}.yaml has no perception.{section}: "
                                       f"{section}_object is not set up on this profile")
    return policy


def sight_of(env, view, setup, location_id, code="not_ready"):
    """The source camera's Sight of a location, or StepFailure(code) when it has no area or floor teach there, or
    when either does not hold in the source's current camera pose epoch (A13: camera_moved, or code when it is not
    not_ready: a place is unverifiable). The source's epoch is read from this machine's runs/camera_pose."""
    sid, topic = setup.camera[:2]
    area = view.teach.area(location_id, setup.source)
    if area is None:
        raise StepFailure(code, f"{location_id}: no area of {setup.source}'s {CAMERA} is taught there (hive-agent "
                                f"teach area {setup.source} {location_id}): nothing sees the object")
    if (area.sensor, area.topic) != (sid, topic):
        raise StepFailure(code, f"{location_id}: the area was taught on {area.sensor} {area.topic}, the source's "
                                f"{CAMERA} is {sid} {topic}")
    floor = view.teach.floor(setup.source)
    if floor is None:
        raise StepFailure(code, f"{location_id}: no floor teach of {setup.source} (teach.floors): no arena position")
    if (floor.sensor, floor.topic) != (sid, topic):
        raise StepFailure(code, f"the floor of {setup.source} was taught on {floor.sensor} {floor.topic}, its "
                                f"{CAMERA} is {sid} {topic}")
    current = camera_pose.read(env.runs_dir, env.profile, setup.source)
    for what, entry in ((f"area {location_id} of {setup.source}", area), (f"the floor of {setup.source}", floor)):
        if not camera_pose.holds(entry.camera_epoch, current):
            raise StepFailure(camera_pose.CAMERA_MOVED if code == "not_ready" else code,
                              camera_pose.moved_message(what, entry.camera_epoch, current, setup.source))
    return Sight([list(p) for p in area.polygon_px], floor.h_px_to_m, floor.image.width, floor.image.height,
                 current)


def _label(view, object_id):
    label = label_of(object_id, view.perception.inspect_area.labels)
    if label is None:
        raise StepFailure("not_ready", f"{object_id}: no label of perception.inspect_area.labels names it "
                                       f"({', '.join(sorted(view.perception.inspect_area.labels))}; label or "
                                       f"label_<n>)")
    return label


def _beliefs(health):
    if health.beliefs is None:
        raise StepFailure("not_ready", "no cached beliefs (carried object, location) of the robot")
    return health.beliefs


def _ids_problem(params, keys):
    if not isinstance(params, Mapping) or set(params) != set(keys):
        got = sorted(params) if isinstance(params, Mapping) else params
        return f"params must be exactly {{{', '.join(keys)}}}, got {got}"
    for key in keys:
        if not _is_id(params[key]):
            return f"{key} must be an id, got {params[key]!r}"
    return None


class PickObject(Skill):
    name = "pick_object"
    requires = ()  # the camera is the verification source's: precheck checks it
    failure_codes = (GRASP_MISSED, GRASP_UNCONFIRMED, OBJECT_NOT_PRESENT, AMBIGUOUS_OBJECT, ALREADY_HOLDING, NO_PATH,
                     UNREACHABLE, ROUTE_BLOCKED, NAV_CANCELED, NAV_FAILED,
                     NOT_ARRIVED, LOCALIZATION_INVALID, SENSOR_STALE, IMAGE_UNUSABLE, SERVICE_UNAVAILABLE,
                     COMMAND_EXPIRED, OBSERVER_LEASE, PLACE_NOT_TAUGHT, "not_ready", "bad_plan", "skill_error")

    def params_problem(self, params):
        return _ids_problem(params, ("object_id",))

    def setup(self, env):
        return _body_setup(env, self.name, PICK_PRIMITIVES, turns=True)

    def precheck(self, env, params, health):
        """(code, message) to reject at acceptance, else None. The cached health only, never MCP."""
        try:
            setup = self.setup(env)
            view = env.view()
            _policy(env, view, "pick")
            beliefs = _beliefs(health)
            carried, location = beliefs.get("carried_object"), beliefs.get("location_id")
            if carried is not None:
                return ALREADY_HOLDING, f"holding {carried}: place it first"
            if location is None:
                return "not_ready", ("pick_object picks at the robot's location: it is unknown (navigate_to a taught "
                                     "place first)")
            _label(view, params["object_id"])
            sight_of(env, view, setup, location)
        except teach_model.ArenaDataError as exc:
            return "not_ready", f"arena: {exc}"
        except StepFailure as failure:
            return failure.code, failure.message
        place = view.teach.place(location, env.robot_id)
        if place is None:
            return PLACE_NOT_TAUGHT, f"no place {location} is taught for {env.robot_id} on profile {env.profile}"
        return lease_problem(health) or _localization_problem(health.localization, place.epoch,
                                                              health.localization_error)

    def ready_problem(self, env, view, error, health):
        return _ready_problem(self, env, view, error, health, "pick")


class PlaceObject(Skill):
    name = "place_object"
    requires = ()
    failure_codes = (RELEASE_UNCONFIRMED, NOT_HOLDING, WRONG_LOCATION, PLACE_UNVERIFIABLE, LOCALIZATION_INVALID,
                     SENSOR_STALE, IMAGE_UNUSABLE, SERVICE_UNAVAILABLE, COMMAND_EXPIRED, OBSERVER_LEASE,
                     PLACE_NOT_TAUGHT, "not_ready", "bad_plan", "skill_error")
    report_list = "place_locations"

    def params_problem(self, params):
        return _ids_problem(params, ("object_id", "location_id"))

    def setup(self, env):
        return _body_setup(env, self.name, PLACE_PRIMITIVES, turns=False)

    def precheck(self, env, params, health):
        oid, location_id = params["object_id"], params["location_id"]
        try:
            setup = self.setup(env)
            view = env.view()
            _policy(env, view, "place")
            beliefs = _beliefs(health)
            carried, location = beliefs.get("carried_object"), beliefs.get("location_id")
            if carried != oid:
                return NOT_HOLDING, f"holding {carried or 'nothing'}, not {oid}"
            if location != location_id:
                return WRONG_LOCATION, f"at {location or 'an unknown location'}, not {location_id}"
            _label(view, oid)
            sight_of(env, view, setup, location_id, PLACE_UNVERIFIABLE)
        except teach_model.ArenaDataError as exc:
            return "not_ready", f"arena: {exc}"
        except StepFailure as failure:
            return failure.code, failure.message
        place = view.teach.place(location_id, env.robot_id)
        if place is None:
            return PLACE_NOT_TAUGHT, f"no place {location_id} is taught for {env.robot_id} on profile {env.profile}"
        return lease_problem(health) or _localization_problem(health.localization, place.epoch,
                                                              health.localization_error)

    def ready_problem(self, env, view, error, health):
        return _ready_problem(self, env, view, error, health, "place")

    def listed(self, env, view, health):
        """The places taught for this robot in the ok localization's epoch that the source's camera can verify."""
        state = health.localization
        if state is None or not state.ok:
            return ()
        try:
            setup = self.setup(env)
            _policy(env, view, "place")
        except StepFailure:
            return ()

        def problem(location_id):
            try:
                sight_of(env, view, setup, location_id)
            except StepFailure as failure:
                return failure.message
            return None if view.teach.place(location_id, env.robot_id).epoch == state.epoch else "epoch"
        return self._taught_ids(env, view.teach.places, problem)


def _ready_problem(skill, env, view, error, health, section):
    try:
        skill.setup(env)
        if error is not None:
            return "not_ready", f"arena: {error}"
        _policy(env, view, section)
    except StepFailure as failure:
        return failure.code, failure.message
    problem = lease_problem(health)
    if problem is not None:
        return problem
    state = health.localization
    if state is None or not state.ok:  # any epoch: each place carries its own
        return _localization_problem(state, None, health.localization_error)
    return None


# ------------------------------------------------------------------ the plans' steps (the attempts and the bound)
def loc_steps(env, view, setup):
    """A fresh localization state, read and classified (ok, in the place's epoch)."""
    ms = fresh_timeout_ms(env, view, setup.loc)
    return [{"id": "fresh_loc", "primitive": "check_fresh", "args": {"sensor": setup.loc[0], "timeout_ms": ms}},
            {"id": "loc", "primitive": "read", "args": {"sensor": setup.loc[0], "timeout_ms": ms}},
            {"id": "loc_ok", "primitive": "classify", "args": {"check": "localization"}}]


def pose_steps(env, view, setup, policy):
    """The localization check, then pose_reads fresh reads of the tracked pose."""
    ms = fresh_timeout_ms(env, view, setup.pose)
    return loc_steps(env, view, setup) + [
        {"id": "fresh_pose", "primitive": "check_fresh", "args": {"sensor": setup.pose[0], "timeout_ms": ms}}] + [
        {"id": f"pose_{k}", "primitive": "read", "args": {"sensor": setup.pose[0], "timeout_ms": ms}}
        for k in range(1, policy.pose_reads + 1)]


def peer_steps(env, view, setup):
    """A fresh frame of the verification source's camera, through its read-only peer session."""
    robot, ms = setup.source, fresh_timeout_ms(env, view, setup.camera)
    return [{"id": "peer_fresh", "primitive": "peer_check_fresh",
             "args": {"robot": robot, "sensor": CAMERA, "timeout_ms": ms}},
            {"id": "frame", "primitive": "peer_snapshot", "args": {"robot": robot, "sensor": CAMERA, "timeout_ms": ms}}]


def move_steps(env, view, setup, policy, v, w, duration_s):
    """One timed move through the guard, then the tracked pose."""
    return [{"id": "move", "primitive": "timed_move", "args": {"v": _r(v), "w": _r(w), "duration_s": _r(duration_s, 3)}}
            ] + pose_steps(env, view, setup, policy)


def gripper_steps(setup, open_):
    """gripper_set, then actuation_s for the jaws to move (no witness: the verifier looks later)."""
    ids = ("open", "opened") if open_ else ("close", "closed")
    return [{"id": ids[0], "primitive": "gripper_set", "args": {"open": open_}},
            {"id": ids[1], "primitive": "wait", "args": {"seconds": setup.actuation_s}}]


def side_steps(env, view, setup, policy, sides):
    """path_check of each side's pre-grasp and back-off poses (approach_sides)."""
    steps = loc_steps(env, view, setup)
    for k, (pre, back) in enumerate(sides):
        for what, pose in (("pre", pre), ("back", back)):
            steps.append({"id": f"side{k}_{what}", "primitive": "path_check",
                          "args": {"x": _r(pose[0]), "y": _r(pose[1]), "yaw": _yaw(pose[2]),
                                   "timeout_ms": policy.path_timeout_ms}})
    return steps


def go_steps(env, view, setup, policy, goal):
    """The localization check, path_check and nav_goal to goal {x, y, yaw}."""
    return loc_steps(env, view, setup) + [
        {"id": "path", "primitive": "path_check", "args": {**goal, "timeout_ms": policy.path_timeout_ms}},
        {"id": "go", "primitive": "nav_goal", "args": {**goal, "timeout_ms": policy.nav_timeout_ms}}]


def confirmable(view, setup):
    """True when a back-off the tracker dropped can be confirmed again: a tracked body with a track_state sensor and
    the profile's navigate_to_tracked confirm drive (its validated speed and duration)."""
    return setup.track is not None and view.perception.navigate_to_tracked is not None


def confirm_steps(env, view, setup, policy):
    """The confirm drive of a back-off the tracker dropped: wait for the localizer to judge the dropped move, a
    fresh track state (this robot's, of the place's epoch, ok or unconfirmed) and an idle guard, then the body's
    navigate_to_tracked confirm drive backward (the back-off's own direction), the confirmation and the tracked
    pose."""
    nav, ms = view.perception.navigate_to_tracked, fresh_timeout_ms(env, view, setup.track)
    return [{"id": "judged", "primitive": "wait", "args": {"seconds": JUDGED_WAIT_S}},
            {"id": "fresh_track", "primitive": "check_fresh", "args": {"sensor": setup.track[0], "timeout_ms": ms}},
            {"id": "track", "primitive": "read", "args": {"sensor": setup.track[0], "timeout_ms": ms}},
            {"id": "confirm_ready", "primitive": "classify",
             "args": {"check": CONFIRM_READY, "timeout_ms": GUARD_READY_WAIT_MS}},
            {"id": "confirm_track", "primitive": "timed_move",
             "args": {"v": -nav.confirm_v_mps, "w": 0.0, "duration_s": nav.confirm_s}},
            {"id": "confirmed", "primitive": "classify", "args": {"check": CONFIRMED, "timeout_ms": CONFIRM_WAIT_MS}},
            ] + pose_steps(env, view, setup, policy)


def _drive_bound(env, view, setup, policy, cap_m):
    """The most one closed-loop drive (_Attempt._drive) takes: max_moves plans of a move and the tracked pose, the
    moves' durations at most move_max_s each and cap_m / v in all (the commanded travel cap)."""
    still = plan_seconds(move_steps(env, view, setup, policy, setup.v, 0.0, 0.0))
    return policy.max_moves * still + min(policy.max_moves * policy.move_max_s, cap_m / setup.v)


def elapsed_bound(env, view, name):
    """The most one attempt of pick_object or place_object takes (the A9 timeouts gate): every plan the attempt can
    publish, in its order, each loop at its most iterations (max_turns turns of move_max_s; per drive, as
    _drive_bound); a plan as base.plan_seconds. No LLM choice and no recovery: the plans are the skill's own.
    StepFailure(not_ready) when the skill is not set up on this body and profile (as its precheck)."""
    skill, section = {"pick_object": (PickObject(), "pick"), "place_object": (PlaceObject(), "place")}[name]
    setup = skill.setup(env)
    p = _policy(env, view, section)
    pose, peer = plan_seconds(pose_steps(env, view, setup, p)), plan_seconds(peer_steps(env, view, setup))
    look = plan_seconds(pose_steps(env, view, setup, p) + peer_steps(env, view, setup))  # locate / release check
    grip = plan_seconds(gripper_steps(setup, True))
    back = _drive_bound(env, view, setup, p, TRAVEL_CAP * p.backoff_m)
    if confirmable(view, setup):  # one confirm drive per back-off (_Attempt._drive)
        back += plan_seconds(confirm_steps(env, view, setup, p))
    if name == "place_object":
        return look + grip + back + peer
    here = (0.0, 0.0, 0.0)  # a plan's time does not depend on the poses it names
    sides = plan_seconds(side_steps(env, view, setup, p, [(here, here)] * 2))  # approach_sides: two sides
    go = plan_seconds(go_steps(env, view, setup, p, {"x": 0.0, "y": 0.0, "yaw": 0.0}))
    turns = p.max_turns * plan_seconds(move_steps(env, view, setup, p, 0.0, setup.w, p.move_max_s))
    final = _drive_bound(env, view, setup, p, TRAVEL_CAP * max(p.max_final_m, p.final_tol_m))
    # locate, sides, go, arrival, re-observe, turns, open, final approach, close, grasp pose, back off, verify
    return look + sides + go + pose + peer + turns + grip + final + grip + pose + back + peer


# ------------------------------------------------------------------ the attempts
async def run_pick_object(skill, env, ctx, params):
    """One attempt of pick_object: the coroutine the instance runs (ctx: core.skills.SkillContext)."""
    return await _Pick(skill, env, ctx, params).run()


async def run_place_object(skill, env, ctx, params):
    """One attempt of place_object: the coroutine the instance runs (ctx: core.skills.SkillContext)."""
    return await _Place(skill, env, ctx, params).run()


class _Attempt:
    section = ""
    unconfirmed = ""  # the code of an attempt that fails after its effect
    moved = ""  # the code of a frame taken after the source camera's pose epoch changed (A13)

    def __init__(self, skill, env, ctx, params):
        self.skill, self.env, self.ctx, self.params = skill, env, ctx, dict(params)
        self.log = AttemptLog(env.runs_dir / (ctx.run_id or "no_run") / f"{ctx.attempt_id}.jsonl")
        self.run_ = self.setup = self.view = self.policy = self.sight = self.label = self.place = None
        self.frames = []
        self.ratio = {"turn": 1.0, 1: 1.0, -1: 1.0}

    async def run(self):
        self.log.write("attempt", robot_id=self.env.robot_id, skill=self.skill.name, params=self.params,
                       profile=self.env.profile, body_digest=self.env.body.digest)
        try:
            self.view = self.env.view()
            self.setup = self.skill.setup(self.env)
            self.policy = _policy(self.env, self.view, self.section)
            self.label = _label(self.view, self.params["object_id"])
            self.prepare()
        except teach_model.ArenaDataError as exc:
            return self._end(_failed(StepFailure("not_ready", f"arena: {exc}")))
        except StepFailure as failure:
            return self._end(_failed(failure))
        self.run_ = Run(self.env, self.params, self.ctx.attempt_id, self.ctx.run_id, self.view, self.log,
                        RecordingClient(self.ctx.client, self.log), ctx=self.ctx)
        self.log.write("setup", source=self.setup.source, jaw_c_m=self.setup.jaw_c, v_mps=self.setup.v,
                       w_radps=round(self.setup.w, 4), policy=self.policy.model_dump(), epoch=self.place.epoch)
        try:
            out = await self.attempt()
        except StepFailure as failure:
            effect = self.ctx.effect_possible
            self.log.write("step_failed", step=failure.step, code=failure.code, message=failure.message,
                           effect=effect)
            if not effect:
                return self._end(_failed(failure))
            out = Outcome("uncertain", {}, {"code": self.unconfirmed,
                                            "message": f"{failure.code} at {failure.step}: {failure.message}"[:300]})
        return self._end(out)

    def _end(self, out):
        self.log.write("outcome", status=out.status, result=out.result, error=out.error,
                       observations=out.observations)
        return out

    # ---------------------------------------------------------------- plans
    async def _run_plan(self, steps, rationale, probe=False):
        """Validate, log, publish and run one plan; {step id: output}. probe: a path_check that rules its pose out
        (NO_PATH, unreachable) is that step's output (its StepFailure), not the plan's failure."""
        plan = sp.StepPlan.model_validate({
            "schema": sp.SCHEMA, "attempt_id": self.ctx.attempt_id, "robot_id": self.env.robot_id,
            "skill": self.skill.name, "body_digest": self.env.body.digest, "steps": steps,
            "commit_point": steps[-1]["id"], "planner": "template", "rationale": rationale[:600]})
        problems = sp.plan_problems(plan, self.env.body)
        self.log.write("plan", plan=plan.as_json(), problems=problems)
        if problems:
            raise StepFailure("bad_plan", "; ".join(problems))
        self.ctx.publish_plan(plan.as_json())
        outputs = {}
        for step in plan.steps:
            try:
                if step.primitive == "classify":
                    value = await self._classify(step, outputs)
                else:
                    value = await run_primitive(self.run_, step)
            except StepFailure as failure:
                if probe and step.primitive == "path_check" and failure.code in _SIDE_REJECT:
                    self.log.write("step", step=step.id, primitive=step.primitive, ok=False, code=failure.code)
                    outputs[step.id] = failure
                    continue
                raise
            outputs[step.id] = value
            self.log.write("step", step=step.id, primitive=step.primitive, ok=True)
        return outputs

    async def _classify(self, step, outputs):
        check = step.args.get("check")
        if check == "localization":
            return self._localized(outputs.get("loc"), step.id)
        if check == CONFIRM_READY:
            return await self._confirm_ready(outputs.get("track"), step)
        if check == CONFIRMED:
            return await NavigateTo._confirmed(self.run_, step, self.place)
        raise StepFailure("skill_error", f"{self.skill.name} has no classify check {check!r}", step.id)

    async def _confirm_ready(self, message, step):
        """The track state before a back-off's confirm drive: this robot's, of the place's epoch, ok or unconfirmed
        (lost, ambiguous and the observer's reasons: no confirm drive), then the guard idle. The confirm strip ahead
        of the car is not checked: this drive goes backward, along the back-off."""
        try:
            track = track_state_of(message)
        except ValueError as exc:
            raise StepFailure(LOCALIZATION_INVALID, f"track_state: {exc}", step.id) from None
        if track.tracked != self.env.robot_id:
            raise StepFailure(LOCALIZATION_INVALID, f"the track state is of {track.tracked}, not of this robot",
                              step.id)
        if track.epoch != self.place.epoch:
            raise StepFailure(LOCALIZATION_INVALID, (f"the track is of observer epoch {track.epoch}, not the place's "
                                                     f"epoch {self.place.epoch}"), step.id)
        if track.reason not in (None, UNCONFIRMED):
            raise StepFailure(LOCALIZATION_INVALID, f"{_track_text(track)}: no confirm drive", step.id)
        reads = await NavigateTo._guard_idle(self.run_, step)
        self.log.write("confirm_ready", step=step.id, guard_reads=reads, **track.as_dict())
        return track.as_dict()

    def _localized(self, message, step_id):
        try:
            state = localization_of(message)
        except ValueError as exc:
            raise StepFailure(LOCALIZATION_INVALID, f"localization_state: {exc}", step_id) from None
        problem = _localization_problem(state, self.place.epoch)
        if problem is not None:
            raise StepFailure(problem[0], problem[1], step_id)
        return state.as_dict()

    def _pose_steps(self):
        return pose_steps(self.env, self.view, self.setup, self.policy)

    def _peer_steps(self):
        return peer_steps(self.env, self.view, self.setup)

    def _mean_pose(self, outputs, why):
        poses = []
        for k in range(1, self.policy.pose_reads + 1):
            try:
                poses.append(reading.map_pose_of(outputs[f"pose_{k}"]))
            except ValueError as exc:  # NotInMap is a ValueError
                raise StepFailure(LOCALIZATION_INVALID, f"robot_pose: {exc}", f"pose_{k}") from None
        x = sum(p[0] for p in poses) / len(poses)
        y = sum(p[1] for p in poses) / len(poses)
        yaw = math.atan2(sum(math.sin(p[2]) for p in poses), sum(math.cos(p[2]) for p in poses))
        spread = max(_dist(p, (x, y)) for p in poses)
        self.log.write("pose", why=why, x=_r(x), y=_r(y), yaw=_r(yaw), reads=len(poses), spread_m=_r(spread))
        return x, y, yaw

    async def _pose(self, why):
        return self._mean_pose(await self._run_plan(self._pose_steps(), f"{why}: the tracked pose"), why)

    async def _move(self, v, w, duration_s, why):
        """One timed move through the guard, then the tracked pose."""
        out = await self._run_plan(move_steps(self.env, self.view, self.setup, self.policy, v, w, duration_s), why)
        return self._mean_pose(out, why)

    async def _drive(self, here, distance, cap_m, why, confirm=False):
        """Straight moves at the floor speed until the car moved `distance` (signed, along the heading of `here`)
        within final_tol_m, at most max_moves moves and cap_m commanded in total. The pose after.
        confirm (a back-off): once per drive, a move whose localization check fails (the tracker dropped the track
        during it) is followed by the confirm drive (confirm_steps), one fixed drive on top of cap_m (elapsed_bound
        counts it apart): the car makes about half of a commanded back-off move, so a back-off's moves command
        nearly all of cap_m (gated run 11's L3). It counts into the travel, so no move follows it once cap_m is
        spent. Any other failure, or a second one, ends the drive. A confirm drive that took the car past `distance`
        ends it too: no move back, each further move is one more the tracker could drop."""
        p, v = self.policy, self.setup.v
        start, heading = here, (math.cos(here[2]), math.sin(here[2]))
        moves, travel, again = 0, 0.0, False
        confirm = confirm and confirmable(self.view, self.setup)
        while True:
            done = (here[0] - start[0]) * heading[0] + (here[1] - start[1]) * heading[1]
            left = distance - done
            budget_s = (cap_m - travel) / v
            if abs(left) <= p.final_tol_m or moves >= p.max_moves or budget_s < MIN_MOVE_S \
                    or (again and left * distance < 0):
                return here
            sign = 1 if left > 0 else -1
            duration = min(_clamp(abs(left) / (v * self.ratio[sign]), MIN_MOVE_S, p.move_max_s), budget_s)
            duration = math.floor(duration * 1000) / 1000  # the step's ms: never past the travel cap
            before = here
            try:
                here = await self._move(sign * v, 0.0, duration, f"{why} {moves + 1}: {left:+.3f} m to go")
            except StepFailure as failure:
                if not confirm or failure.code != LOCALIZATION_INVALID or failure.step != "loc_ok":
                    raise
                nav = self.view.perception.navigate_to_tracked
                confirm, again = False, True
                here = await self._reconfirm(failure, why)
                moves, travel = moves + 1, travel + v * duration + nav.confirm_v_mps * nav.confirm_s
                continue
            achieved = sign * ((here[0] - before[0]) * heading[0] + (here[1] - before[1]) * heading[1])
            self.ratio[sign] = _learn(achieved, v * duration)
            moves, travel = moves + 1, travel + v * duration

    async def _back_off(self, start, why):
        """Back off backoff_m from start closed loop; (pose after, back_m as the tracker shows it)."""
        backoff = self.policy.backoff_m
        here = await self._drive(start, -backoff, TRAVEL_CAP * backoff, why, confirm=True)
        back_m = -((here[0] - start[0]) * math.cos(start[2]) + (here[1] - start[1]) * math.sin(start[2]))
        self.log.write("back_off", back_m=_r(back_m), planned_m=backoff)
        return here, back_m

    async def _reconfirm(self, failure, why):
        """The confirm drive after a back-off move the tracker dropped; the tracked pose once confirmed. The move it
        follows teaches no ratio: its pose is unknown."""
        self.log.write("reconfirm", after=f"{failure.code} at {failure.step}: {failure.message}"[:300])
        steps = confirm_steps(self.env, self.view, self.setup, self.policy)
        out = await self._run_plan(steps, f"{why}: the tracker dropped the track during the move; confirm it again")
        return self._mean_pose(out, f"{why}: confirmed again")

    def _frame(self, snap, step_id):
        """The decoded frame of a peer snapshot. A frame byte-identical to an earlier one of this attempt (a frozen
        camera), an undecodable one, a flat one (blackout) or one of another size than the floor teach's is refused,
        and so is every frame once the source's camera pose epoch is no longer the one the Sight holds in (A13: the
        camera moved; after the effect the attempt ends uncertain)."""
        current = camera_pose.read(self.env.runs_dir, self.env.profile, self.setup.source)
        if current != self.sight.epoch:
            raise StepFailure(self.moved, f"{self.setup.source}'s camera pose epoch changed during the attempt "
                                          f"({self.sight.epoch} -> {current}): its area and floor no longer hold",
                              step_id)
        digest = hashlib.sha256(snap.data).hexdigest()
        if digest in self.frames:
            raise StepFailure(SENSOR_STALE, f"the {self.setup.source} frame is byte-identical to an earlier one of "
                                            f"this attempt: the camera is frozen", step_id)
        self.frames.append(digest)
        bgr = cv2.imdecode(np.frombuffer(snap.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise StepFailure(SENSOR_STALE, "the snapshot is not a decodable image", step_id)
        std = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).std())
        floor = self.view.perception.capture_image.min_pixel_std
        if std < floor:
            raise StepFailure(IMAGE_UNUSABLE, f"frame grey-level std {std:.2f} < {floor:g}: no contrast (blackout?)",
                              step_id)
        height, width = bgr.shape[:2]
        if (width, height) != (self.sight.width, self.sight.height):
            raise StepFailure(SENSOR_STALE, f"the frame is {width}x{height}, the floor was taught on "
                                            f"{self.sight.width}x{self.sight.height}", step_id)
        path = self.env.runs_dir / (self.ctx.run_id or "no_run") / "images" / \
            f"{self.ctx.attempt_id}_{len(self.frames)}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(snap.data)
        self.log.write("frame", k=len(self.frames), path=str(path), sha256=digest, grey_std=round(std, 2))
        return bgr

    def _found(self, bgr, polygon=None):
        """floor_blobs of a frame _frame accepted (its size is the floor teach's)."""
        return floor_blobs(bgr, self.sight.h, self.view.perception.inspect_area, self.label, self.sight.polygon,
                           polygon)

    def _log_blobs(self, why, found):
        self.log.write("blobs", why=why, label=self.label,
                       blobs=[{"contact_px": px, "xy_m": None if xy is None else [_r(xy[0], 3), _r(xy[1], 3)]}
                              for px, xy in found])


class _Pick(_Attempt):
    section = "pick"
    unconfirmed = GRASP_UNCONFIRMED
    moved = camera_pose.CAMERA_MOVED

    def prepare(self):
        beliefs = self.ctx.beliefs()
        location = beliefs.get("location_id") if isinstance(beliefs, Mapping) else None
        if location is None:
            raise StepFailure("not_ready", "pick_object picks at the robot's location: it is unknown")
        self.location = location
        self.sight = sight_of(self.env, self.view, self.setup, location)
        self.place = self.view.teach.place(location, self.env.robot_id)
        if self.place is None:
            raise StepFailure(PLACE_NOT_TAUGHT, f"no place {location} is taught for {self.env.robot_id}")

    def _clear_of_fingers(self, here, spot, oid):
        """Before a turn of the face step: a turn about the pose origin moves every point of the jaws on a circle
        about it, the finger tips (jaw_x_max_m ahead, jaw_half_width_m across) on the largest. An object the jaw can
        grasp reaches at most jaw_half_width_m from its centre, so a centre at least jaw_half_width_m outside the tips'
        circle keeps the whole object outside every finger's path, at any bearing; closer, a turn could sweep a finger
        into it: NOT_ARRIVED, no turn (the spot is located once: after a contact it would be stale). The guard trusts
        the tracked pose and the spot, as the face does: no margin for their error."""
        s = self.setup
        ahead, across = _car_frame(here, spot)
        tips = math.hypot(s.jaw_x_max, s.jaw_half_m)
        if math.hypot(ahead, across) - s.jaw_half_m < tips:
            raise StepFailure(NOT_ARRIVED, f"{oid} is {ahead:+.3f} m ahead and {across:+.3f} m across, not clear of "
                                           f"the finger tips (its centre within {s.jaw_half_m:g} m of the "
                                           f"{tips:.3f} m circle they sweep): a turn could push it with a finger, "
                                           f"no turn")

    async def attempt(self):
        s, p, oid = self.setup, self.policy, self.params["object_id"]
        # locate: where the car is, and one frame of the camera
        out = await self._run_plan(self._pose_steps() + self._peer_steps(),
                                   f"locate {oid} at {self.location} in {s.source}'s view")
        here = self._mean_pose(out, "locate")
        bgr = self._frame(out["frame"], "frame")
        whole = self._found(bgr)
        self._log_blobs("locate: the whole frame", whole)
        jaw = _jaw(here, s.jaw_c)
        if any(xy is not None and _dist(xy, jaw) <= p.jaw_radius_m for _, xy in whole):
            raise StepFailure(GRASP_UNCONFIRMED, f"a {self.label} blob is already at the jaw: the car may hold an "
                                                 f"object it does not know of; pick_object moves nothing", "frame")
        inside = self._found(bgr, self.sight.polygon)
        self._log_blobs(f"locate: inside {self.location}", inside)
        if not inside:
            raise StepFailure(OBJECT_NOT_PRESENT, f"no {self.label} blob inside {self.location} in {s.source}'s "
                                                  f"view", "frame")
        if len(inside) > 1:
            raise StepFailure(AMBIGUOUS_OBJECT, f"{len(inside)} {self.label} blobs inside {self.location}: which one "
                                                f"is {oid}?", "frame")
        (px, spot), = inside
        if spot is None:
            raise StepFailure(OBJECT_NOT_PRESENT, f"the {self.label} blob at pixel {px} is at or above the floor's "
                                                  f"horizon: no arena position", "frame")
        # the side: the two approaches across the line of sight, both poses of a side free on the static map
        try:
            sides = approach_sides(self.sight.h, px, self.sight.height, spot, s.jaw_c + p.standoff_m,
                                   s.jaw_c + p.backoff_m)
        except ValueError as exc:
            raise StepFailure(OBJECT_NOT_PRESENT, str(exc), "frame") from None
        out = await self._run_plan(side_steps(self.env, self.view, s, p, sides),
                                   f"path_check both approaches to {oid} at ({spot[0]:.3f}, {spot[1]:.3f})", probe=True)
        passing, rejected = [], []
        for k in range(len(sides)):
            answers = [out[f"side{k}_pre"], out[f"side{k}_back"]]
            bad = [a for a in answers if isinstance(a, StepFailure)]
            if bad:
                rejected.append(f"side {k}: {bad[0].code}")
            else:
                passing.append((answers[0]["length_m"], k))
        self.log.write("sides", spot=[_r(spot[0]), _r(spot[1])], sides=[
            {"pre": [_r(v) for v in pre], "back": [_r(v) for v in back]} for pre, back in sides],
            passing=[k for _, k in passing], rejected=rejected)
        if not passing:
            raise StepFailure(NO_PATH, f"neither approach to {oid} has a free pre-grasp and back-off pose "
                                       f"({'; '.join(rejected)})")
        pre = sides[min(passing)[1]][0]
        # go: the pre-grasp pose, then the tracked arrival
        goal = {"x": _r(pre[0]), "y": _r(pre[1]), "yaw": _yaw(pre[2])}
        await self._run_plan(go_steps(self.env, self.view, s, p, goal), f"drive to the pre-grasp pose of {oid}")
        here = await self._pose("arrival")
        off = _dist(here, pre)
        if off > p.arrival_xy_m:
            raise StepFailure(NOT_ARRIVED, f"the tracked pose is {off:.3f} m from the pre-grasp pose (tolerance "
                                           f"{p.arrival_xy_m:g} m)")
        # re-observe: the object is still where it was located
        out = await self._run_plan(self._peer_steps(), f"re-observe {oid} before the final approach")
        inside = self._found(self._frame(out["frame"], "frame"), self.sight.polygon)
        self._log_blobs("re-observe", inside)
        near = [xy for _, xy in inside if xy is not None and _dist(xy, spot) <= p.jaw_radius_m]
        if len(inside) != 1 or len(near) != 1:
            raise StepFailure(OBJECT_NOT_PRESENT, f"re-observed {len(inside)} {self.label} blob(s) inside "
                                                  f"{self.location}, {len(near)} within {p.jaw_radius_m:g} m of "
                                                  f"where {oid} was: it moved, or another came", "frame")
        spot = near[0]
        # face the object
        for turn in range(p.max_turns + 1):
            error = math.remainder(math.atan2(spot[1] - here[1], spot[0] - here[0]) - here[2], 2 * math.pi)
            if abs(error) <= p.heading_tol_rad:
                break
            self._clear_of_fingers(here, spot, oid)
            if turn == p.max_turns:
                raise StepFailure(NOT_ARRIVED, f"after {p.max_turns} turns the bearing error is {error:+.3f} rad "
                                               f"(tolerance {p.heading_tol_rad:g})")
            sign = 1 if error > 0 else -1
            duration = _clamp(abs(error) / (s.w * self.ratio["turn"]), MIN_MOVE_S, p.move_max_s)
            before = here
            here = await self._move(0.0, sign * s.w, duration, f"turn {turn + 1} toward {oid}: {error:+.3f} rad")
            achieved = sign * math.remainder(here[2] - before[2], 2 * math.pi)
            self.ratio["turn"] = _learn(achieved, s.w * duration)
        ahead, across = _car_frame(here, spot)
        reach = ahead - s.jaw_c
        if abs(reach) > p.max_final_m or abs(across) > s.jaw_half_m:
            raise StepFailure(NOT_ARRIVED, f"{oid} is {reach:+.3f} m ahead of the jaw centre and {across:+.3f} m "
                                           f"across (limits {p.max_final_m:g}, {s.jaw_half_m:g})")
        # the final approach with the jaws open
        await self._run_plan(gripper_steps(s, True), "open the gripper for the final approach")
        here = await self._drive(here, reach, TRAVEL_CAP * max(abs(reach), p.final_tol_m), "final approach")
        ahead, across = _car_frame(here, spot)
        if abs(ahead - s.jaw_c) > p.final_tol_m or abs(across) > s.jaw_half_m:
            raise StepFailure(NOT_ARRIVED, f"after the final approach {oid} is {ahead - s.jaw_c:+.3f} m ahead of the "
                                           f"jaw centre and {across:+.3f} m across (tolerances {p.final_tol_m:g}, "
                                           f"{s.jaw_half_m:g})")
        # the effect: close, back off, look
        self.ctx.mark_effect()
        self.log.write("effect", what="close", spot=[_r(spot[0]), _r(spot[1])])
        await self._run_plan(gripper_steps(s, False), f"close the gripper on {oid}")
        grasp = await self._pose("grasp")
        here, back_m = await self._back_off(grasp, "back off")
        out = await self._run_plan(self._peer_steps(), f"look whether {oid} went back with the jaw")
        whole = self._found(self._frame(out["frame"], "frame"))
        self._log_blobs("verify", whole)
        jaw = _jaw(here, s.jaw_c)
        verdict, why = held_verdict([xy for _, xy in whole if xy is not None], jaw, spot, back_m, p.backoff_m,
                                    p.jaw_radius_m)
        self.log.write("verdict", verdict=verdict, why=why, back_m=_r(back_m), jaw=[_r(v) for v in jaw],
                       spot=[_r(spot[0]), _r(spot[1])])
        if verdict == HELD:
            self.ctx.set_carried(oid)
        return pick_outcome(verdict, why, oid, self.location)


class _Place(_Attempt):
    section = "place"
    unconfirmed = RELEASE_UNCONFIRMED
    moved = PLACE_UNVERIFIABLE

    def prepare(self):
        self.location = self.params["location_id"]
        self.sight = sight_of(self.env, self.view, self.setup, self.location, PLACE_UNVERIFIABLE)
        self.place = self.view.teach.place(self.location, self.env.robot_id)
        if self.place is None:
            raise StepFailure(PLACE_NOT_TAUGHT, f"no place {self.location} is taught for {self.env.robot_id}")

    async def attempt(self):
        s, p, oid = self.setup, self.policy, self.params["object_id"]
        out = await self._run_plan(self._pose_steps() + self._peer_steps(),
                                   f"check the car is at {self.location} and {s.source} sees it")
        here = self._mean_pose(out, "release")
        taught = (self.place.pose.x, self.place.pose.y)
        off = _dist(here, taught)
        if off > p.arrival_xy_m:
            raise StepFailure(WRONG_LOCATION, f"the tracked pose is {off:.3f} m from the taught {self.location} pose "
                                              f"(tolerance {p.arrival_xy_m:g} m): nothing opens")
        self._frame(out["frame"], "frame")
        release_jaw = _jaw(here, s.jaw_c)
        self.ctx.mark_effect()
        self.log.write("effect", what="open", release_jaw=[_r(v) for v in release_jaw])
        await self._run_plan(gripper_steps(s, True), f"open the gripper to let {oid} go at {self.location}")
        here, back_m = await self._back_off(here, "back off")
        out = await self._run_plan(self._peer_steps(), f"look whether {oid} stayed at the release spot")
        found = [(px, xy) for px, xy in self._found(self._frame(out["frame"], "frame")) if xy is not None]
        self._log_blobs("verify", found)
        now_jaw = _jaw(here, s.jaw_c)
        verdict, why = release_verdict(found, self.sight.polygon, release_jaw, now_jaw, back_m, p.backoff_m,
                                       p.jaw_radius_m)
        self.log.write("verdict", verdict=verdict, why=why, back_m=_r(back_m), jaw=[_r(v) for v in now_jaw],
                       release_jaw=[_r(v) for v in release_jaw])
        if verdict != RELEASED:
            return Outcome("uncertain", {}, {"code": RELEASE_UNCONFIRMED, "message": why})
        xy = next(xy for _, xy in found if _dist(xy, release_jaw) <= p.jaw_radius_m)
        self.ctx.set_carried(None)
        seen = {"kind": "object_seen", "entity_id": oid, "location_id": self.location, "label": self.label,
                "attrs": {"placed_by": self.env.robot_id, "xy_m": [_r(xy[0], 3), _r(xy[1], 3)]}}
        return Outcome("succeeded", {"object_id": oid, "released": True, "location_id": self.location},
                       observations=[seen])
