"""hive-agent teach: an operator teaches a robot's route regions and image areas on THIS profile's sensors.

    hive-agent teach [--root DIR] route <robot_id> <route_id> [--plot-only]
                     [--bearing FROM TO --distance MIN MAX] [--timeout-ms N]
        Reads one scan and writes its polar PNG (bearings in the scan's own frame). With the region given (degrees
        counter-clockwise from FROM to TO, metres), it reads perception.scan_route.baseline_scans more scans as
        the empty-route baseline (per beam: the median; the scans must be new messages, stable within margin_m at or
        beyond the region's near edge, and classify clear against their own baseline) and writes
        teach.routes.<route_id>.<robot_id>.
    hive-agent teach [--root DIR] area <robot_id> <area_id> [--snapshot-only] [--snapshot PNG]
                     [--polygon "x,y x,y x,y ..."]
        Takes a snapshot (or reuses --snapshot, the image the vertices were read from), writes it with a pixel grid,
        and with --polygon (image pixels, x right, y down) writes teach.areas.<area_id>.<robot_id>.
    hive-agent teach [--root DIR] place <robot_id> <location_id> [--timeout-ms N]
        With the robot standing at the location (driven there under the operator's control): reads
        /hive/localization_state (must be ok), a new /hive/robot_pose (map frame), saves the SLAM map
        (save_map: <location_id>_<stamp>.pgm/.yaml), reads the state again (the same epoch: no SLAM reset in
        between), checks the pose lies on the saved map, writes the map with the pose drawn on it and
        teach.places.<location_id>.<robot_id> (the pose, the epoch, the map's path and sha256). A place holds
        only while that epoch lasts: after a SLAM reset navigate_to refuses it until it is taught again.
        A tracked body (localization tracked, A10) has the peer localizer's pose and saves no map: the place is
        taught on the localizer's static map (the run runs/track/<robot_id>.env names) in the observer's epoch and
        noted "tracked". It reads /hive/localization_state (ok), a new /hive/robot_pose, /hive/track_state (ok, of
        this robot) and the state again (the same epoch, the one the localizer started in), and refuses a place
        the parked observer cannot see: the line from the observer's pose to the place crosses a cell occupied on
        both the observer's map and the tracked map. Re-teach it after an observer nav restart (a new epoch).
    hive-agent teach [--root DIR] floor <robot_id> [--snapshot-only] [--snapshot PNG] [--clicked "u,v u,v ..."]
                     [--marks "x,y x,y ..."]
        A fixed camera's floor homography (A11) from at least perception.floor.min_marks marks lying on the floor
        at known arena coordinates (metres). Blob mode finds the marks with perception.floor.mark_profile over the
        whole image (each at least min_mark_px pixels; its floor contact pixel is its lowest row), numbers them left
        to right and pairs them in that order with --marks; two marks closer than min_mark_gap_px in u are refused.
        With --clicked the pixels are read off the grid and paired in the order given. The fit's RMS reprojection
        error above perception.floor.max_reprojection_px (a mistyped coordinate) is refused; else it writes
        teach.floors.<robot_id> (the marks, H and the RMS). Remove the marks before any trial.
    hive-agent teach [--root DIR] approach <robot_id> --standoff-m D
        The camera's approach stop (A13, approach_object): with one object of a profiled colour
        (perception.inspect_area.labels) set with its near edge D m ahead of the car's front, centred, it takes a
        snapshot and finds the blobs of every profiled label over the whole frame (each at least
        perception.approach_object.min_blob_px pixels). Exactly one blob, off centre by at most center_tol_px, is
        taught: teach.approaches.<robot_id> = its bottom row (stop_row), its label, D and the image. The contact row
        does not depend on the colour, so one stop serves every label. It depends only on how the camera is mounted,
        so it carries no camera pose epoch. Remove the object after it.

An area and a floor hold only where the camera stood (A13): each records the camera pose epoch its snapshot was taken
in (runs/camera_pose/<profile>/<robot>.json; a first camera teach starts one). A new snapshot is refused when the
epoch changed while it was taken; a saved one (--snapshot) carries the epoch next to it (<stem>.camera_epoch.json) and
is refused once the camera moved since, or without that record.

Without --bearing / --polygon / --marks the values are asked on a terminal. Everything goes to runs/teach/<profile>/<robot>/
and to arena/arena.<profile>.yaml of the active profile only (HIVE_FLEET): laptop teach data is `emulated`,
desktop teach data `observed`, and an arena never takes another profile's entries. Route, area and location ids
must be ids of the arena file (only the ids are read). Exit status: 0 ok, 1 refused, 2 usage error."""
import argparse
import asyncio
import datetime as dt
import hashlib
import json
import math
import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from hive_agent.body import BodyLoadError, load_body
from hive_agent.body.strict_yaml import StrictYamlError, load_yaml_strict
from hive_agent.core.health import localization_of, track_state_of
from hive_agent.skills import camera_pose, floor, reading, scan_classify as sc
from hive_agent.skills.mapping import grid as gd
from hive_agent.skills.vision import find_blobs, polygon_area_px

from . import model, plot, store

DEFAULT_TIMEOUT_MS = 3000
SAVE_MAP_TIMEOUT_S = 30.0  # slam_toolbox runs map_saver_cli, which first waits for one /map message
PROFILES = ("laptop", "desktop")
TRACK_START_SCHEMA = "hive.track-start.v1"  # hive_car_stack peer_localizer START_SCHEMA
TRACK_FILES = ("map.pgm", "map.yaml", "observer_map.pgm", "observer_map.yaml")  # the localizer's run (start.json)


class TeachError(Exception):
    """A refusal: printed as `teach: <message>`, exit status 1."""


class _Usage(Exception):
    pass


def _parser():
    parser = argparse.ArgumentParser(prog="hive-agent teach",
                                     description="Teach route regions, image areas and map places.")
    parser.add_argument("--root", help="the agent repo (default: $HIVE_AGENT_ROOT, else this source tree)")
    sub = parser.add_subparsers(dest="what", required=True)
    route = sub.add_parser("route", help="a scan region and its empty-route baseline")
    route.add_argument("robot_id")
    route.add_argument("route_id")
    route.add_argument("--plot-only", action="store_true", help="only write the polar PNG of one scan")
    route.add_argument("--bearing", nargs=2, type=float, metavar=("FROM", "TO"), help="degrees, scan frame")
    route.add_argument("--distance", nargs=2, type=float, metavar=("MIN", "MAX"), help="metres")
    route.add_argument("--timeout-ms", type=int, default=DEFAULT_TIMEOUT_MS)
    area = sub.add_parser("area", help="an image polygon of an area or location")
    area.add_argument("robot_id")
    area.add_argument("area_id")
    area.add_argument("--snapshot-only", action="store_true", help="only save a snapshot and its grid")
    area.add_argument("--snapshot", help="the saved snapshot PNG the polygon was read from")
    area.add_argument("--polygon", help='vertices "x,y x,y x,y ..." in image pixels')
    place = sub.add_parser("place", help="the robot's map pose at a location (SLAM localization)")
    place.add_argument("robot_id")
    place.add_argument("location_id")
    place.add_argument("--timeout-ms", type=int, default=DEFAULT_TIMEOUT_MS)
    flr = sub.add_parser("floor", help="a fixed camera's floor homography from marks at typed arena coordinates")
    flr.add_argument("robot_id")
    flr.add_argument("--snapshot-only", action="store_true", help="only save a snapshot and number the marks")
    flr.add_argument("--snapshot", help="the saved snapshot PNG the marks were numbered on")
    flr.add_argument("--clicked", help='mark pixels "u,v u,v ..." read off the grid, in the order of --marks')
    flr.add_argument("--marks", help='arena coordinates "x,y x,y ..." (metres), left to right (or --clicked order)')
    appr = sub.add_parser("approach", help="the camera's approach stop: one profiled object D m ahead, centred")
    appr.add_argument("robot_id")
    appr.add_argument("--standoff-m", type=float, required=True,
                      help="metres from the car's front to the object's near edge")
    return parser


def default_root(environ):
    if environ.get("HIVE_AGENT_ROOT"):
        return Path(environ["HIVE_AGENT_ROOT"])
    tree = Path(__file__).resolve().parents[3]
    if (tree / "robots").is_dir():
        return tree
    raise TeachError("cannot find the agent repo: pass --root or set HIVE_AGENT_ROOT")


def resolve_profile(environ, root):
    from hive_agent.core.instance import resolve_profile as resolve
    try:
        return resolve(environ, root)
    except ValueError as exc:
        raise TeachError(str(exc)) from None


def _default_car_factory(root, robot_id, profile, body, log_dir, environ):
    from hive_agent.core.instance import default_car_factory
    return default_car_factory(root, robot_id, profile, body, log_dir, environ)


class _Ctx:
    def __init__(self, args, root, profile, environ, car_factory, out, err, interactive):
        self.args, self.root, self.profile, self.environ = args, root, profile, environ
        self.out, self.err, self.interactive = out, err, interactive
        try:
            self.body = load_body(root / "robots", args.robot_id, profile)
        except BodyLoadError as exc:
            raise TeachError(str(exc)) from None
        self.dir = root / "runs" / "teach" / profile / args.robot_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.car_factory = car_factory
        self.stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    def say(self, text):
        print(text, file=self.out)

    def car(self):
        return self.car_factory(self.root, self.args.robot_id, self.profile, self.body, self.dir, self.environ)()

    def rel(self, path):
        try:
            return str(Path(path).resolve().relative_to(self.root.resolve()))
        except ValueError:
            return str(path)

    def ask(self, prompt, missing):
        if not self.interactive or not sys.stdin.isatty():
            raise TeachError(missing)
        return input(prompt)


def _sensor(body, kind):
    """(sensor id, topic, type) of the body's first sensor of kind with a known topic and type."""
    for sensor in body.summary()["sensors"]:
        if sensor["kind"] != kind:
            continue
        sid = sensor["id"]
        topic, mtype = body.facts.get(f"{sid}.topic"), body.facts.get(f"{sid}.type")
        if topic is not None and mtype is not None and topic.known and mtype.known:
            return sid, topic.value, mtype.value
    raise TeachError(f"{body.robot_id} has no {kind} sensor with a known topic and type in its body")


def _arena_ids(root, profile, section):
    path = store.arena_path(root, profile)
    try:
        data = load_yaml_strict(path)
    except StrictYamlError as exc:
        raise TeachError(str(exc)) from None
    return {item.get("id") for item in (data or {}).get(section) or [] if isinstance(item, dict)}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ route


def _region_args(ctx):
    a = ctx.args
    if a.bearing is None or a.distance is None:
        text = ctx.ask("bearing FROM TO (deg) and distance MIN MAX (m), e.g. -60 -20 0.5 2.0: ",
                       "give --bearing FROM TO and --distance MIN MAX (or run on a terminal to be asked)")
        try:
            b0, b1, d0, d1 = (float(v) for v in text.split())
        except ValueError:
            raise TeachError(f"expected four numbers, got {text!r}") from None
        return (b0, b1), (d0, d1)
    return tuple(a.bearing), tuple(a.distance)


async def _route(ctx):
    a = ctx.args
    sid, topic, mtype = _sensor(ctx.body, "lidar")
    if a.route_id not in _arena_ids(ctx.root, ctx.profile, "routes"):
        raise TeachError(f"{a.route_id} is not a route id of arena.{ctx.profile}.yaml")
    try:
        view = store.load_view(ctx.root, ctx.profile)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    params = view.perception.scan_route
    base_png = ctx.dir / f"{a.route_id}_{ctx.stamp}.png"
    async with ctx.car() as client:
        first = (await client.read(topic, mtype, a.timeout_ms)).message
        (ctx.dir / f"{a.route_id}_{ctx.stamp}.scan.json").write_text(json.dumps(first), encoding="utf-8")
        title = [f"{a.robot_id} {topic} ({ctx.profile}), one scan, {ctx.stamp}",
                 "bearing: the scan's own angle in degrees, 0 = right, counter-clockwise positive"]
        plot.polar_png(first, base_png, title_lines=title)
        ctx.say(f"polar plot: {ctx.rel(base_png)}")
        if a.plot_only:
            ctx.say(f"next: hive-agent teach route {a.robot_id} {a.route_id} --bearing FROM TO --distance MIN MAX")
            return
        bearing, distance = _region_args(ctx)
        geometry = model.ScanGeometry(angle_min_rad=float(first["angle_min"]),
                                      angle_increment_rad=float(first["angle_increment"]),
                                      beams=len(first["ranges"]))
        beams = sc.region_beams(geometry, bearing)
        if len(beams) < params.min_points:
            raise TeachError(f"the region holds {len(beams)} beams, fewer than min_points {params.min_points}")
        scans = []
        for _ in range(params.baseline_scans):  # each a NEW message: AgenticROS returns the latest one
            after = reading.stamp_of(scans[-1] if scans else first)
            try:
                scans.append((await reading.read_newer(client, topic, mtype, a.timeout_ms, after=after)).message)
            except reading.NoNewMessage as exc:
                raise TeachError(f"baseline scans are stale ({exc}): is the scan publishing?") from None
    entry, record = _baseline_entry(ctx, sid, topic, geometry, beams, bearing, distance, scans, params)
    record_path = ctx.dir / f"{a.route_id}_{ctx.stamp}.record.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    entry["record"], entry["record_sha256"] = ctx.rel(record_path), _sha256(record_path)
    try:
        path = store.write_entry(ctx.root, ctx.profile, "routes", a.route_id, a.robot_id, entry)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    region_png = ctx.dir / f"{a.route_id}_{ctx.stamp}.region.png"
    plot.polar_png(scans[-1], region_png, region=(*bearing, *distance),
                   baseline=list(zip(beams, entry["baseline_m"])),
                   title_lines=[f"{a.robot_id} {a.route_id}: taught region (red) and baseline (green)"])
    known = [b for b in entry["baseline_m"] if b is not None]
    ctx.say(f"region: {len(beams)} beams, bearing {bearing[0]:g}..{bearing[1]:g} deg, distance {distance[0]:g}.."
            f"{distance[1]:g} m; baseline returns {len(known)} of {len(beams)}"
            + (f" ({min(known):.3f}..{max(known):.3f} m)" if known else ""))
    ctx.say(f"region plot: {ctx.rel(region_png)}")
    ctx.say(f"wrote teach.routes.{a.route_id}.{a.robot_id} to {ctx.rel(path)}")


def _baseline_entry(ctx, sid, topic, geometry, beams, bearing, distance, scans, params):
    try:
        values = [sc.scan_values(m, geometry) for m in scans]
    except sc.ScanDataError as exc:
        raise TeachError(f"baseline scan: {exc}") from None
    stamps = [sc._stamp(m) for m in scans]
    if any(s is None for s in stamps) or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise TeachError(f"baseline scans are stale (stamps do not increase: {stamps}): is the scan publishing?")
    baseline = sc.baseline_of(values, beams)
    if all(b is None for b in baseline):
        raise TeachError("no baseline return in the region: the region sees nothing")
    # Stability counts what scan_route can count (sc.closer_count: a return inside the band, closer than the baseline
    # by the margin). A return nearer than the region never counts, and nothing in the region can be closer than it,
    # so it is left out. A return beyond the far edge never counts either, and any baseline at or beyond far + margin
    # counts every return in the band as closer, so such returns are clamped there: a beam flickering between two
    # static surfaces behind the region (A10: the parked gripper car's corner and the wall behind it) is stable.
    near, far = distance
    cap = far + params.margin_m
    for beam in beams:
        finite = [min(v[beam], cap) for v in values if v[beam] is not None and v[beam] >= near]
        if finite and max(finite) - min(finite) > params.margin_m:
            raise TeachError(f"baseline is not stable: beam {beam} varies by {max(finite) - min(finite):.3f} m "
                             f"between {near:g} m and {cap:g} m (> margin {params.margin_m:g} m); is something "
                             f"moving in the region?")
    entry = {
        "profile": ctx.profile, "evidence": model.TEACH_EVIDENCE[ctx.profile], "taught_at": _now(),
        "sensor": sid, "topic": topic, "bearing_deg": list(bearing), "distance_m": list(distance),
        "scan": geometry.model_dump(), "beams": list(beams),
        "baseline_m": [None if b is None else round(b, 4) for b in baseline],
        "baseline_scans": len(scans), "record": "pending", "record_sha256": "0" * 64,
    }
    route = model.RouteTeach.model_validate(entry)
    verdict = sc.classify(scans, route, params)
    if verdict.status != "clear":
        raise TeachError(f"baseline self-check: the baseline scans classify {verdict.status} against their own "
                         f"baseline ({verdict.reason})")
    # classify reads only the first `scans`: no baseline scan may vote blocked against its own baseline (A11 run 1:
    # beams empty in most baseline scans had no baseline, and the later scans where they returned voted blocked)
    counts = [sc.closer_count(v, route, params.margin_m) for v in values]
    voting = [k + 1 for k, c in enumerate(counts) if c >= params.min_points]
    if voting:
        raise TeachError(f"baseline self-check: baseline scans {voting} each hold >= {params.min_points} returns "
                         f"closer than their own baseline (counts {counts})")
    ctx.say(f"baseline self-check: clear ({verdict.reason}; all {len(counts)} baseline scans hold < "
            f"{params.min_points} closer returns)")
    record = {"schema": "hive.teach-record.v1", "robot_id": ctx.args.robot_id, "route_id": ctx.args.route_id,
              "profile": ctx.profile, "bearing_deg": list(bearing), "distance_m": list(distance), "scans": scans}
    return entry, record


# ------------------------------------------------------------------ area


def _parse_polygon(text):
    try:
        pts = [tuple(float(v) for v in pair.split(",")) for pair in text.split()]
    except ValueError:
        raise TeachError(f'polygon must be "x,y x,y x,y ...", got {text!r}') from None
    if len(pts) < 3 or any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in pts):
        raise TeachError(f'polygon must be at least 3 "x,y" vertices, got {text!r}')
    return pts


def _epoch_record(snap_path):
    return snap_path.with_name(snap_path.stem + ".camera_epoch.json")


def _saved_epoch(ctx, snap_path):
    """The camera pose epoch a saved snapshot was taken in, refused unless the camera is still in it (A13)."""
    record = _epoch_record(snap_path)
    try:
        taken = json.loads(record.read_text(encoding="utf-8")).get("camera_epoch")
    except (OSError, ValueError, AttributeError):
        taken = None
    if not camera_pose.is_token(taken):
        raise TeachError(f"{ctx.rel(snap_path)} has no camera pose epoch record ({ctx.rel(record)}): take a new "
                         f"snapshot with --snapshot-only")
    current = camera_pose.read(ctx.root / "runs", ctx.profile, ctx.args.robot_id)
    if current != taken:
        raise TeachError(f"{ctx.rel(snap_path)} was taken in camera pose epoch {taken}, {ctx.args.robot_id}'s camera "
                         f"is now in {current or 'an unknown epoch'}: it moved since; take a new snapshot")
    return taken


async def _snapshot(ctx, name):
    """(path, BGR image, camera pose epoch) of --snapshot, else of a new snapshot saved as <name>_<stamp>.png with
    its pixel grid and its epoch record."""
    a = ctx.args
    if a.snapshot:
        snap_path = Path(a.snapshot)
        if not snap_path.is_file():
            raise TeachError(f"--snapshot {snap_path} is not a file")
        epoch = _saved_epoch(ctx, snap_path)
    else:
        runs = ctx.root / "runs"
        epoch = camera_pose.current_or_new(runs, ctx.profile, a.robot_id)
        async with ctx.car() as client:
            snap = await client.snapshot()
        if camera_pose.read(runs, ctx.profile, a.robot_id) != epoch:
            raise TeachError(f"{a.robot_id}'s camera moved during the snapshot (its camera pose epoch changed): take "
                             f"it again with the car standing still")
        snap_path = ctx.dir / f"{name}_{ctx.stamp}.png"
        snap_path.write_bytes(snap.data)
        _epoch_record(snap_path).write_text(json.dumps({"camera_epoch": epoch}) + "\n", encoding="utf-8")
    bgr = cv2.imdecode(np.frombuffer(snap_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise TeachError(f"{snap_path} is not an image")
    if not a.snapshot:
        height, width = bgr.shape[:2]
        grid = ctx.dir / f"{name}_{ctx.stamp}.grid.png"
        plot.grid_png(bgr, grid)
        ctx.say(f"snapshot: {ctx.rel(snap_path)} ({width}x{height}); with a pixel grid: {ctx.rel(grid)}")
    return snap_path, bgr, epoch


async def _area(ctx):
    a = ctx.args
    sid, topic, _ = _sensor(ctx.body, "camera")
    if "snapshot" not in ctx.body.primitives:
        raise TeachError(f"{a.robot_id}'s body has no snapshot primitive")
    if a.area_id not in _arena_ids(ctx.root, ctx.profile, "zones"):
        raise TeachError(f"{a.area_id} is not a zone id of arena.{ctx.profile}.yaml")
    try:
        view = store.load_view(ctx.root, ctx.profile)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    snap_path, bgr, epoch = await _snapshot(ctx, a.area_id)
    height, width = bgr.shape[:2]
    if a.snapshot_only:
        ctx.say(f'next: hive-agent teach area {a.robot_id} {a.area_id} --snapshot {ctx.rel(snap_path)} '
                f'--polygon "x,y x,y x,y ..."')
        return
    text = a.polygon or ctx.ask(f"{a.area_id} polygon (x,y x,y ...): ",
                                'give --polygon "x,y x,y x,y ..." (or run on a terminal to be asked)')
    polygon = _parse_polygon(text)
    entry = {"profile": ctx.profile, "evidence": model.TEACH_EVIDENCE[ctx.profile], "taught_at": _now(),
             "sensor": sid, "topic": topic,
             "image": {"width": width, "height": height, "path": ctx.rel(snap_path), "sha256": _sha256(snap_path)},
             "polygon_px": [list(p) for p in polygon], "camera_epoch": epoch}
    try:
        path = store.write_entry(ctx.root, ctx.profile, "areas", a.area_id, a.robot_id, entry)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    shown = ctx.dir / f"{a.area_id}_{ctx.stamp}.polygon.png"
    plot.polygon_png(bgr, polygon, shown, a.area_id)
    area_px = polygon_area_px(polygon)
    min_blob = view.perception.inspect_area.min_blob_fraction * area_px
    ctx.say(f"polygon: {len(polygon)} vertices, {area_px:.0f} px^2; min blob {min_blob:.1f} px "
            f"(min_blob_fraction {view.perception.inspect_area.min_blob_fraction:g})")
    ctx.say(f"polygon plot: {ctx.rel(shown)}")
    ctx.say(f"wrote teach.areas.{a.area_id}.{a.robot_id} to {ctx.rel(path)}")


# ------------------------------------------------------------------ approach (A13)


async def _approach(ctx):
    a = ctx.args
    sid, topic, _ = _sensor(ctx.body, "camera")
    if "snapshot" not in ctx.body.primitives:
        raise TeachError(f"{a.robot_id}'s body has no snapshot primitive")
    if not (math.isfinite(a.standoff_m) and a.standoff_m > 0):
        raise TeachError(f"--standoff-m must be a positive number of metres, got {a.standoff_m:g}")
    try:
        view = store.load_view(ctx.root, ctx.profile)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    policy, section = view.perception.approach_object, view.perception.inspect_area
    if policy is None or section is None:
        raise TeachError(f"arena.{ctx.profile}.yaml has no perception.approach_object or perception.inspect_area: an "
                         f"approach teach needs the approach thresholds and the colour profiles first")
    async with ctx.car() as client:
        snap = await client.snapshot()
    snap_path = ctx.dir / f"approach_{ctx.stamp}.png"
    snap_path.write_bytes(snap.data)
    bgr = cv2.imdecode(np.frombuffer(snap.data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise TeachError(f"{ctx.rel(snap_path)} is not an image")
    height, width = bgr.shape[:2]
    frame = [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
    found = [(label, blob) for label in section.labels
             for blob in find_blobs(bgr, frame, section.profile_for(label), kernel_px=section.morph_kernel_px,
                                    min_blob_px=policy.min_blob_px)]
    ctx.say(f"snapshot: {ctx.rel(snap_path)} ({width}x{height}); blobs: "
            + (", ".join(f"{label} at x {b.centroid_px[0]:.0f}, bottom row {b.contact_px[1]:.0f}" for label, b in found)
               or "none"))
    if not found:
        raise TeachError(f"no blob of a profiled label ({', '.join(section.labels)}) of at least min_blob_px "
                         f"{policy.min_blob_px} px in the frame: set one object {a.standoff_m:g} m ahead of the car's "
                         f"front, centred")
    if len(found) > 1:
        raise TeachError(f"{len(found)} blobs in the frame: leave exactly one object of a profiled colour in view")
    label, blob = found[0]
    err = float(blob.centroid_px[0]) - (width - 1) / 2
    if abs(err) > policy.center_tol_px:
        raise TeachError(f"the {label} blob is {err:+.0f} px off centre (perception.approach_object.center_tol_px "
                         f"{policy.center_tol_px:g}): centre it ahead of the car")
    stop_row = int(round(float(blob.contact_px[1])))
    entry = {"profile": ctx.profile, "evidence": model.TEACH_EVIDENCE[ctx.profile], "taught_at": _now(),
             "sensor": sid, "topic": topic,
             "image": {"width": width, "height": height, "path": ctx.rel(snap_path), "sha256": _sha256(snap_path)},
             "label": label, "standoff_m": float(a.standoff_m), "stop_row": stop_row, "center_err_px": round(err, 1)}
    try:
        path = store.write_approach(ctx.root, ctx.profile, a.robot_id, entry)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    ctx.say(f"stop row {stop_row} for {label} at {a.standoff_m:g} m (centre error {err:+.1f} px); remove the object")
    ctx.say(f"wrote teach.approaches.{a.robot_id} to {ctx.rel(path)}")


# ------------------------------------------------------------------ floor (A11)


def _parse_pairs(text, flag, unit):
    try:
        pts = [tuple(float(v) for v in pair.split(",")) for pair in text.split()]
    except ValueError:
        raise TeachError(f'{flag} must be "a,b a,b ..." ({unit}), got {text!r}') from None
    if not pts or any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in pts):
        raise TeachError(f'{flag} must be "a,b a,b ..." ({unit}), got {text!r}')
    return pts


def _blob_marks(bgr, policy, kernel_px):
    """The floor contact pixels of the mark_profile blobs over the whole image, left to right."""
    h, w = bgr.shape[:2]
    blobs = find_blobs(bgr, [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)], policy.mark_profile.to_profile(),
                       kernel_px=kernel_px, min_blob_px=policy.min_mark_px)
    if not blobs:
        raise TeachError(f"no marks of perception.floor.mark_profile (at least {policy.min_mark_px} px) in the image")
    return [b.contact_px for b in blobs]


def _check_gaps(pixels, policy):
    for k in range(1, len(pixels)):
        gap = pixels[k][0] - pixels[k - 1][0]
        if gap < policy.min_mark_gap_px:
            raise TeachError(f"marks {k} and {k + 1} are {gap:.1f} px apart in u (perception.floor.min_mark_gap_px "
                             f"{policy.min_mark_gap_px:g}): their left-to-right order is not certain; move one "
                             f"sideways")


async def _floor(ctx):
    a = ctx.args
    sid, topic, _ = _sensor(ctx.body, "camera")
    if "snapshot" not in ctx.body.primitives:
        raise TeachError(f"{a.robot_id}'s body has no snapshot primitive")
    try:
        view = store.load_view(ctx.root, ctx.profile)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    policy = view.perception.floor
    if policy is None:
        raise TeachError(f"no perception.floor in arena.{ctx.profile}.yaml: add the floor acceptance thresholds "
                         f"before a floor teach")
    snap_path, bgr, epoch = await _snapshot(ctx, "floor")
    height, width = bgr.shape[:2]
    if a.clicked is not None:
        mode, pixels = "clicked", _parse_pairs(a.clicked, "--clicked", "image pixels")
    else:
        mode, pixels = "blobs", _blob_marks(bgr, policy, view.perception.inspect_area.morph_kernel_px)
    shown = ctx.dir / f"floor_{ctx.stamp}.marks.png"
    plot.marks_png(bgr, pixels, shown)
    if mode == "blobs":
        ctx.say(f"{len(pixels)} marks, left to right (floor contact pixels): "
                + "; ".join(f"{k}: ({u:.0f}, {v:.0f})" for k, (u, v) in enumerate(pixels, 1)))
        ctx.say(f"numbered: {ctx.rel(shown)}")
        _check_gaps(pixels, policy)
    if a.snapshot_only:
        ctx.say(f'next: hive-agent teach floor {a.robot_id} --snapshot {ctx.rel(snap_path)} --marks "x,y x,y ..." '
                f"(arena metres, one per mark, in this order)")
        return
    text = a.marks or ctx.ask("mark coordinates in order (x,y x,y ..., metres): ",
                              'give --marks "x,y x,y ..." (or run on a terminal to be asked)')
    xy = _parse_pairs(text, "--marks", "arena metres")
    if len(xy) != len(pixels):
        if mode == "blobs":
            raise TeachError(f"{len(pixels)} marks found in the image, {len(xy)} typed: type one x,y per mark, "
                             f"left to right")
        raise TeachError(f"{len(pixels)} --clicked pixels, {len(xy)} --marks: give one coordinate per pixel")
    if len(xy) < policy.min_marks:
        raise TeachError(f"{len(xy)} marks, perception.floor.min_marks is {policy.min_marks}: place more marks")
    try:
        fitted = floor.fit(pixels, xy)
    except floor.FloorError as exc:
        raise TeachError(f"the marks do not fit a floor homography: {exc}") from None
    plot.marks_png(bgr, pixels, shown, reprojected=[floor.to_image(fitted.h, p) for p in xy])
    for k, ((u, v), (x, y), r) in enumerate(zip(pixels, xy, fitted.residuals_px), 1):
        ctx.say(f"  mark {k}: pixel ({u:.1f}, {v:.1f}), typed ({x:g}, {y:g}), residual {r:.2f} px")
    ctx.say(f"RMS {fitted.rms_px:.2f} px (perception.floor.max_reprojection_px {policy.max_reprojection_px:g}); "
            f"marks and their reprojections: {ctx.rel(shown)}")
    entry = {"profile": ctx.profile, "evidence": model.TEACH_EVIDENCE[ctx.profile], "taught_at": _now(),
             "sensor": sid, "topic": topic,
             "image": {"width": width, "height": height, "path": ctx.rel(snap_path), "sha256": _sha256(snap_path)},
             "mode": mode, "marks": [{"px": list(p), "xy_m": list(q)} for p, q in zip(pixels, xy)],
             "h_px_to_m": [list(row) for row in fitted.h], "rms_px": fitted.rms_px, "camera_epoch": epoch}
    try:
        path = store.write_floor(ctx.root, ctx.profile, a.robot_id, entry)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    ctx.say(f"wrote teach.floors.{a.robot_id} to {ctx.rel(path)}")
    ctx.say(f"remove the {len(pixels)} marks from the arena before any trial (no markers during trials)")


# ------------------------------------------------------------------ place

_CELLS = {254: "free", 0: "occupied", 205: "unknown"}  # map_saver's trinary grey levels


_SLAM_HINT = "is the nav stack up and the car localized on the map?"
_TRACK_HINT = "is the peer localizer up (scripts/track_up.sh) and the track confirmed?"


@dataclass(frozen=True)
class _Taught:
    """What one localization method read for a place: the map pose, its epoch, the map it lies on (pgm, grey
    image, resolution, origin, id), the entry's note, report lines, and what the place holds for."""
    pose: tuple
    epoch: int
    pgm: Path
    gray: np.ndarray
    res: float
    origin: tuple
    map_id: str
    holds: str
    note: object = None
    lines: tuple = ()


def _ok_state(message, when, hint=_SLAM_HINT):
    try:
        state = localization_of(message)
    except ValueError as exc:
        raise TeachError(f"localization_state {when}: {exc}") from None
    if not state.ok:
        raise TeachError(f"localization is not ok {when} (epoch {state.epoch}, pose age {state.age_s} s): {hint}")
    return state


def _map_pose(message, source):
    """(x, y, yaw) of a PoseStamped of the map frame."""
    try:
        return reading.map_pose_of(message)
    except reading.NotInMap as exc:
        raise TeachError(f"robot_pose: {exc}: is {source} running?") from None
    except ValueError as exc:
        raise TeachError(f"robot_pose: {exc}") from None


async def _new_pose(ctx, client, topic, mtype, source):
    """(x, y, yaw) of a NEW map pose: AgenticROS returns the latest message, also of a topic that stopped."""
    first = (await client.read(topic, mtype, ctx.args.timeout_ms)).message
    try:
        latest = await reading.read_newer(client, topic, mtype, ctx.args.timeout_ms, after=reading.stamp_of(first))
    except reading.NoNewMessage as exc:
        raise TeachError(f"robot_pose is stale ({exc}): is {source} running?") from None
    return _map_pose(latest.message, source)


def _same_epoch(first, later, why):
    for epoch in later:
        if epoch != first:
            raise TeachError(f"localization epoch changed from {first} to {epoch} while teaching ({why}): teach the "
                             f"place again")


def _map_cell(gray, res, origin, x, y):
    """(column, row, cell name) of the map image pixel under (x, y); refuses a pose off the map."""
    height, width = gray.shape
    ox, oy = origin
    col, up = math.floor((x - ox) / res), math.floor((y - oy) / res)
    if not (0 <= col < width and 0 <= up < height):
        raise TeachError(f"the pose ({x:.3f}, {y:.3f}) is outside the saved map ({width}x{height} cells at {res:g} m, "
                         f"origin ({ox:g}, {oy:g})): is this map the one the robot is localized on?")
    row = height - 1 - up
    return col, row, _CELLS.get(int(gray[row, col]), f"grey {int(gray[row, col])}")


async def _save_map(ctx, client, name):
    step = {"id": "save", "capability": "save_map", "inputs": {"request": {"name": {"data": str(name)}}}}
    _, result = await client.mission([step], name=f"{ctx.args.robot_id} teach save_map",
                                     mission_id=f"hive_teach_{uuid.uuid4().hex[:16]}", timeout_s=SAVE_MAP_TIMEOUT_S)
    mstep = next((s for s in result.steps if isinstance(s, dict) and s.get("id") == "save"), {})
    outputs = mstep.get("outputs") if isinstance(mstep.get("outputs"), dict) else {}
    code = outputs.get("result")
    if not (result.status == "ok" and mstep.get("status") == "ok" and outputs.get("success") is True
            and type(code) is int and code == 0):
        raise TeachError(f"save_map failed: mission {result.status}, step {mstep.get('status')}, result {code!r} "
                         f"({str(result.summary)[:200]})")


def _saved_map(name):
    """(pgm path, grey image, resolution m, origin (x, y)) of the map save_map wrote at name.pgm / name.yaml."""
    pgm, meta_path = Path(f"{name}.pgm"), Path(f"{name}.yaml")
    if not pgm.is_file() or not meta_path.is_file():
        raise TeachError(f"save_map reported success but there is no map file {pgm.name} / {meta_path.name} in "
                         f"{pgm.parent}: does slam_toolbox run on this machine?")
    try:
        meta = load_yaml_strict(meta_path) or {}
    except StrictYamlError as exc:
        raise TeachError(f"map yaml: {exc}") from None
    image = Path(str(meta.get("image", "")))
    image = image if image.is_absolute() else meta_path.parent / image
    if image.resolve() != pgm.resolve():
        raise TeachError(f"{meta_path.name} names image {meta.get('image')!r}, not {pgm.name}")
    res, origin = meta.get("resolution"), meta.get("origin")
    numbers = [res, *origin] if isinstance(origin, list) and len(origin) == 3 else None
    if not numbers or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                              for v in numbers) or not res > 0:
        raise TeachError(f"{meta_path.name}: resolution {res!r} / origin {origin!r} are not a map's")
    if origin[2] != 0:
        raise TeachError(f"{meta_path.name}: origin yaw {origin[2]} is not 0 (not handled)")
    gray = cv2.imread(str(pgm), cv2.IMREAD_UNCHANGED)
    if gray is None or gray.ndim != 2:
        raise TeachError(f"{pgm.name} is not a grey map image")
    return pgm, gray, float(res), (float(origin[0]), float(origin[1]))


async def _slam_place(ctx, sensors):
    a = ctx.args
    _, pose_topic, pose_type = sensors["pose"]
    _, state_topic, state_type = sensors["localization"]
    name = ctx.dir.resolve() / f"{a.location_id}_{ctx.stamp}"
    source = "the nav stack's pose_publisher"
    async with ctx.car() as client:
        before = _ok_state((await client.read(state_topic, state_type, a.timeout_ms)).message, "before the map save")
        pose = await _new_pose(ctx, client, pose_topic, pose_type, source)
        await _save_map(ctx, client, name)
        after = _ok_state((await client.read(state_topic, state_type, a.timeout_ms)).message, "after the map save")
    _same_epoch(before.epoch, (after.epoch,), "a SLAM reset")
    pgm, gray, res, origin = _saved_map(name)
    return _Taught(pose, before.epoch, pgm, gray, res, origin, name.name,
                   holds=f"epoch {before.epoch} lasts (a SLAM reset needs it taught again)")


def _env_values(path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key.strip()] = value.strip()
    return values


def _alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # alive, another user's
        return True
    return True


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _track_run(ctx):
    """(run dir, start document) of the peer localizer scripts/track_up.sh started for the robot and that still runs:
    its static map and the observer pose and epoch it started on, its map files unchanged since."""
    a, observer = ctx.args, ctx.body.observer
    env = ctx.root / "runs" / "track" / f"{a.robot_id}.env"
    if not env.is_file():
        raise TeachError(f"no {ctx.rel(env)}: no peer localizer runs for {a.robot_id} (start it: scripts/track_up.sh "
                         f"{a.robot_id} --observer {observer} --at <location_id> --initial X,Y,YAW)")
    values = _env_values(env)
    pgid = values.get("TRACK_PGID", "")
    if not (pgid.isdigit() and int(pgid) > 0 and _alive(int(pgid))):
        raise TeachError(f"{ctx.rel(env)} names a peer localizer that is not running (pgid {pgid or '?'}): "
                         f"scripts/track_up.sh {a.robot_id} ...")
    if values.get("TRACK_ROBOT") != a.robot_id or values.get("TRACK_OBSERVER") != observer:
        raise TeachError(f"{ctx.rel(env)} names robot {values.get('TRACK_ROBOT')} with observer "
                         f"{values.get('TRACK_OBSERVER')}, not {a.robot_id} with its body's observer {observer}")
    run = Path(values.get("TRACK_DIR", ""))
    run = run if run.is_absolute() else ctx.root / run
    try:
        start = json.loads((run / "start.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TeachError(f"the peer localizer's start.json in {ctx.rel(run)}: {exc}") from None
    if not (isinstance(start, dict) and start.get("schema") == TRACK_START_SCHEMA
            and start.get("tracked") == a.robot_id and start.get("observer") == observer):
        raise TeachError(f"{ctx.rel(run / 'start.json')} is not a {TRACK_START_SCHEMA} start of {a.robot_id} "
                         f"observed by {observer}")
    epoch, at = start.get("lease_epoch"), start.get("observer_pose")
    if not (type(epoch) is int and epoch >= 0 and isinstance(at, dict) and all(_finite(at.get(k)) for k in "xy")):
        raise TeachError(f"{ctx.rel(run / 'start.json')}: lease_epoch {epoch!r} / observer_pose {at!r} are not an "
                         f"epoch and a pose")
    files = start.get("files") if isinstance(start.get("files"), dict) else {}
    for name in TRACK_FILES:
        path = run / name
        if not path.is_file() or files.get(name) != _sha256(path):
            raise TeachError(f"{ctx.rel(path)} is missing or changed since the localizer started: restart it "
                             f"(scripts/track_down.sh {a.robot_id}, then track_up.sh)")
    return run, start


def _ok_track(message, robot_id):
    try:
        track = track_state_of(message)
    except ValueError as exc:
        raise TeachError(f"track_state: {exc}") from None
    if track.tracked != robot_id:
        raise TeachError(f"track_state is of {track.tracked}, not {robot_id}: is this the robot's domain?")
    if not track.ok:
        raise TeachError(f"the track is not ok ({track.reason}): {_TRACK_HINT}")
    return track


def _track_map(ctx, base):
    try:
        return gd.load_map(base)
    except gd.MapFileError as exc:
        raise TeachError(f"the peer localizer's map {ctx.rel(base)}: {exc}") from None


async def _tracked_place(ctx, sensors):
    a, observer = ctx.args, ctx.body.observer
    run, start = _track_run(ctx)
    _, pose_topic, pose_type = sensors["pose"]
    _, state_topic, state_type = sensors["localization"]
    _, track_topic, track_type = sensors["track"]
    async with ctx.car() as client:
        before = _ok_state((await client.read(state_topic, state_type, a.timeout_ms)).message,
                           "before the track check", _TRACK_HINT)
        x, y, yaw = await _new_pose(ctx, client, pose_topic, pose_type, "the peer localizer")
        track = _ok_track((await client.read(track_topic, track_type, a.timeout_ms)).message, a.robot_id)
        after = _ok_state((await client.read(state_topic, state_type, a.timeout_ms)).message,
                          "after the track check", _TRACK_HINT)
    _same_epoch(before.epoch, (track.epoch, after.epoch), f"an epoch change of {observer}")
    if before.epoch != start["lease_epoch"]:
        raise TeachError(f"the peer localizer of {ctx.rel(run)} started in observer epoch {start['lease_epoch']}, "
                         f"the localization reports epoch {before.epoch}: another localizer runs; restart it "
                         f"(scripts/track_down.sh {a.robot_id}, then track_up.sh)")
    nav, seen = _track_map(ctx, run / "map"), _track_map(ctx, run / "observer_map")
    pgm = run / "map.pgm"
    gray = cv2.imread(str(pgm), cv2.IMREAD_UNCHANGED)
    if gray is None or gray.ndim != 2:
        raise TeachError(f"{ctx.rel(pgm)} is not a grey map image")
    res, origin = nav.meta.resolution, (nav.meta.origin_x, nav.meta.origin_y)
    _map_cell(gray, res, origin, x, y)  # a pose off the map is refused before its sight line
    ox, oy = start["observer_pose"]["x"], start["observer_pose"]["y"]
    try:
        blocker = gd.sight_blocker((nav, seen), (ox, oy), (x, y))
    except ValueError as exc:
        raise TeachError(f"the peer localizer's maps in {ctx.rel(run)}: {exc}") from None
    if blocker is not None:
        raise TeachError(f"{observer} at ({ox:.2f}, {oy:.2f}) cannot see {a.location_id} at ({x:.2f}, {y:.2f}): the "
                         f"line of sight crosses the occupied cell at ({blocker[0]:.2f}, {blocker[1]:.2f}); park the "
                         f"observer where it sees the place (scripts/observer_place.py) and start the track again")
    return _Taught((x, y, yaw), before.epoch, pgm, gray, res, origin, f"{run.parent.name}_{run.name}_map",
                   holds=f"observer epoch {before.epoch} lasts (re-teach it after a {observer} nav restart)",
                   note="tracked",
                   lines=(f"{observer} at ({ox:.2f}, {oy:.2f}) sees the place: no cell on the line of sight is "
                          f"occupied on its map", f"pose source: the peer localizer of {ctx.rel(run)}"))


async def _place(ctx):
    a, body = ctx.args, ctx.body
    if body.localization not in ("slam", "tracked"):
        raise TeachError(f"{a.robot_id}'s localization is {body.localization}, not slam or tracked: it has no map "
                         f"pose")
    if body.localization == "slam" and "save_map" not in body.primitives:
        raise TeachError(f"{a.robot_id}'s body has no save_map primitive")
    if a.location_id not in _arena_ids(ctx.root, ctx.profile, "zones"):
        raise TeachError(f"{a.location_id} is not a zone id of arena.{ctx.profile}.yaml")
    try:
        store.load_view(ctx.root, ctx.profile)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    sensors = {kind: (sid, topic, mtype) for sid, kind, topic, mtype, _ in body.pose_sensors()}
    read = _tracked_place if body.localization == "tracked" else _slam_place
    t = await read(ctx, sensors)
    x, y, yaw = t.pose
    col, row, cell = _map_cell(t.gray, t.res, t.origin, x, y)
    height, width = t.gray.shape
    shown = ctx.dir / f"{a.location_id}_{ctx.stamp}.place.png"
    plot.place_png(t.gray, (col, row), yaw, shown,
                   [f"{a.robot_id} at {a.location_id} ({ctx.profile}), {ctx.stamp}, epoch {t.epoch}"
                    + (f" ({t.note})" if t.note else ""),
                    f"map pose x {x:.3f} m, y {y:.3f} m, yaw {yaw:.3f} rad; cell {cell}"])
    pose_sid, pose_topic, _ = sensors["pose"]
    entry = {"profile": ctx.profile, "evidence": model.TEACH_EVIDENCE[ctx.profile], "taught_at": _now(),
             "sensor": pose_sid, "topic": pose_topic, "frame_id": "map",
             "pose": {"x": round(x, 6), "y": round(y, 6), "yaw": max(-math.pi, min(math.pi, round(yaw, 6)))},
             "epoch": t.epoch, "map": {"id": t.map_id, "path": ctx.rel(t.pgm), "sha256": _sha256(t.pgm)}}
    if t.note:
        entry["note"] = t.note
    try:
        path = store.write_entry(ctx.root, ctx.profile, "places", a.location_id, a.robot_id, entry)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    ctx.say(f"pose: x {x:.3f} m, y {y:.3f} m, yaw {yaw:.3f} rad (map), localization epoch {t.epoch}")
    ctx.say(f"map: {ctx.rel(t.pgm)} ({width}x{height} cells at {t.res:g} m); map cell at the pose: {cell}"
            + ("" if cell == "free" else " (the robot should stand on free space: look at the plot)"))
    for line in t.lines:
        ctx.say(line)
    ctx.say(f"place plot: {ctx.rel(shown)}")
    ctx.say(f"wrote teach.places.{a.location_id}.{a.robot_id} to {ctx.rel(path)}"
            + (f" (noted {t.note})" if t.note else "") + f"; it holds while {t.holds}")


# ------------------------------------------------------------------ main


def main(argv=None, environ=None, car_factory=None, out=None, err=None, interactive=True):
    environ = os.environ if environ is None else environ
    out, err = out or sys.stdout, err or sys.stderr
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    try:
        root = Path(args.root) if args.root else default_root(environ)
        profile = resolve_profile(environ, root)
        ctx = _Ctx(args, root, profile, environ, car_factory or _default_car_factory, out, err, interactive)
        ctx.say(f"teach {args.what} {args.robot_id}: profile {profile}, evidence {model.TEACH_EVIDENCE[profile]}")
        asyncio.run({"route": _route, "area": _area, "place": _place, "floor": _floor,
                     "approach": _approach}[args.what](ctx))
    except TeachError as exc:
        print(f"teach: {exc}", file=err)
        return 1
    except Exception as exc:  # noqa: BLE001 - a car or file error is a refusal with its text, not a traceback
        print(f"teach: {type(exc).__name__}: {exc}", file=err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
