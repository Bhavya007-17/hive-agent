"""hive-agent teach: an operator teaches a robot's route regions and image areas on THIS profile's sensors.

    hive-agent teach [--root DIR] route <robot_id> <route_id> [--plot-only]
                     [--bearing FROM TO --distance MIN MAX] [--timeout-ms N]
        Reads one scan and writes its polar PNG (bearings in the scan's own frame). With the region given (degrees
        counter-clockwise from FROM to TO, metres), it reads perception.scan_route.scans more scans as the
        empty-route baseline (per beam: the median; the scans must be new messages, stable within margin_m, and
        classify clear against their own baseline) and writes teach.routes.<route_id>.<robot_id>.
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

Without --bearing / --polygon the values are asked on a terminal. Everything goes to runs/teach/<profile>/<robot>/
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
from pathlib import Path

import cv2
import numpy as np

from hive_agent.body import BodyLoadError, load_body
from hive_agent.body.strict_yaml import StrictYamlError, load_yaml_strict
from hive_agent.core.health import localization_of
from hive_agent.skills import reading, scan_classify as sc
from hive_agent.skills.vision import polygon_area_px

from . import model, plot, store

DEFAULT_TIMEOUT_MS = 3000
SAVE_MAP_TIMEOUT_S = 30.0  # slam_toolbox runs map_saver_cli, which first waits for one /map message
PROFILES = ("laptop", "desktop")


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
        for _ in range(params.scans):  # each a NEW message: AgenticROS returns the latest one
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
    for beam in beams:
        finite = [v[beam] for v in values if v[beam] is not None]
        if finite and max(finite) - min(finite) > params.margin_m:
            raise TeachError(f"baseline is not stable: beam {beam} varies by {max(finite) - min(finite):.3f} m "
                             f"(> margin {params.margin_m:g} m); is something moving in the region?")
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
    ctx.say(f"baseline self-check: clear ({verdict.reason})")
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
    if a.snapshot:
        snap_path = Path(a.snapshot)
        if not snap_path.is_file():
            raise TeachError(f"--snapshot {snap_path} is not a file")
    else:
        async with ctx.car() as client:
            snap = await client.snapshot()
        snap_path = ctx.dir / f"{a.area_id}_{ctx.stamp}.png"
        snap_path.write_bytes(snap.data)
    bgr = cv2.imdecode(np.frombuffer(snap_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise TeachError(f"{snap_path} is not an image")
    height, width = bgr.shape[:2]
    if not a.snapshot:
        grid = ctx.dir / f"{a.area_id}_{ctx.stamp}.grid.png"
        plot.grid_png(bgr, grid)
        ctx.say(f"snapshot: {ctx.rel(snap_path)} ({width}x{height}); with a pixel grid: {ctx.rel(grid)}")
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
             "polygon_px": [list(p) for p in polygon]}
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


# ------------------------------------------------------------------ place

_CELLS = {254: "free", 0: "occupied", 205: "unknown"}  # map_saver's trinary grey levels


def _ok_state(message, when):
    try:
        state = localization_of(message)
    except ValueError as exc:
        raise TeachError(f"localization_state {when}: {exc}") from None
    if not state.ok:
        raise TeachError(f"localization is not ok {when} (epoch {state.epoch}, pose age {state.age_s} s): is the nav "
                         f"stack up and the car localized on the map?")
    return state


def _map_pose(message):
    """(x, y, yaw) of a PoseStamped of the map frame."""
    header = message.get("header") if isinstance(message, dict) else None
    frame = (header or {}).get("frame_id")
    if frame != "map":
        raise TeachError(f"robot_pose is in frame {frame}, not map: is the nav stack's pose_publisher running?")
    try:
        p, q = message["pose"]["position"], message["pose"]["orientation"]
        values = [p["x"], p["y"], q["x"], q["y"], q["z"], q["w"]]
    except (KeyError, TypeError):
        raise TeachError("robot_pose is not a geometry_msgs/PoseStamped") from None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
        raise TeachError(f"robot_pose holds a value that is not a finite number: {values}")
    x, y, qx, qy, qz, qw = (float(v) for v in values)
    return x, y, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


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


async def _place(ctx):
    a, body = ctx.args, ctx.body
    if body.localization != "slam":
        raise TeachError(f"{a.robot_id}'s localization is {body.localization}, not slam: it has no map pose")
    if "save_map" not in body.primitives:
        raise TeachError(f"{a.robot_id}'s body has no save_map primitive")
    if a.location_id not in _arena_ids(ctx.root, ctx.profile, "zones"):
        raise TeachError(f"{a.location_id} is not a zone id of arena.{ctx.profile}.yaml")
    try:
        store.load_view(ctx.root, ctx.profile)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    sensors = {kind: (sid, topic, mtype) for sid, kind, topic, mtype, _ in body.pose_sensors()}
    pose_sid, pose_topic, pose_type = sensors["pose"]
    _, state_topic, state_type = sensors["localization"]
    name = ctx.dir.resolve() / f"{a.location_id}_{ctx.stamp}"
    async with ctx.car() as client:
        before = _ok_state((await client.read(state_topic, state_type, a.timeout_ms)).message, "before the map save")
        first = (await client.read(pose_topic, pose_type, a.timeout_ms)).message
        try:  # a NEW pose: AgenticROS returns the latest message, also of a topic that stopped
            latest = await reading.read_newer(client, pose_topic, pose_type, a.timeout_ms,
                                              after=reading.stamp_of(first))
        except reading.NoNewMessage as exc:
            raise TeachError(f"robot_pose is stale ({exc}): is the nav stack's pose_publisher running?") from None
        x, y, yaw = _map_pose(latest.message)
        await _save_map(ctx, client, name)
        after = _ok_state((await client.read(state_topic, state_type, a.timeout_ms)).message, "after the map save")
    if after.epoch != before.epoch:
        raise TeachError(f"localization epoch changed from {before.epoch} to {after.epoch} while teaching (a SLAM "
                         f"reset): teach the place again")
    pgm, gray, res, (ox, oy) = _saved_map(name)
    height, width = gray.shape
    col, up = math.floor((x - ox) / res), math.floor((y - oy) / res)
    if not (0 <= col < width and 0 <= up < height):
        raise TeachError(f"the pose ({x:.3f}, {y:.3f}) is outside the saved map ({width}x{height} cells at {res:g} m, "
                         f"origin ({ox:g}, {oy:g})): is this map the one the robot is localized on?")
    row = height - 1 - up
    cell = _CELLS.get(int(gray[row, col]), f"grey {int(gray[row, col])}")
    shown = ctx.dir / f"{a.location_id}_{ctx.stamp}.place.png"
    plot.place_png(gray, (col, row), yaw, shown,
                   [f"{a.robot_id} at {a.location_id} ({ctx.profile}), {ctx.stamp}, epoch {before.epoch}",
                    f"map pose x {x:.3f} m, y {y:.3f} m, yaw {yaw:.3f} rad; cell {cell}"])
    entry = {"profile": ctx.profile, "evidence": model.TEACH_EVIDENCE[ctx.profile], "taught_at": _now(),
             "sensor": pose_sid, "topic": pose_topic, "frame_id": "map",
             "pose": {"x": round(x, 6), "y": round(y, 6), "yaw": max(-math.pi, min(math.pi, round(yaw, 6)))},
             "epoch": before.epoch, "map": {"id": name.name, "path": ctx.rel(pgm), "sha256": _sha256(pgm)}}
    try:
        path = store.write_entry(ctx.root, ctx.profile, "places", a.location_id, a.robot_id, entry)
    except model.ArenaDataError as exc:
        raise TeachError(str(exc)) from None
    ctx.say(f"pose: x {x:.3f} m, y {y:.3f} m, yaw {yaw:.3f} rad (map), localization epoch {before.epoch}")
    ctx.say(f"map: {ctx.rel(pgm)} ({width}x{height} cells at {res:g} m); map cell at the pose: {cell}"
            + ("" if cell == "free" else " (the robot should stand on free space: look at the plot)"))
    ctx.say(f"place plot: {ctx.rel(shown)}")
    ctx.say(f"wrote teach.places.{a.location_id}.{a.robot_id} to {ctx.rel(path)}; it holds while epoch "
            f"{before.epoch} lasts (a SLAM reset needs it taught again)")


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
        asyncio.run({"route": _route, "area": _area, "place": _place}[args.what](ctx))
    except TeachError as exc:
        print(f"teach: {exc}", file=err)
        return 1
    except Exception as exc:  # noqa: BLE001 - a car or file error is a refusal with its text, not a traceback
        print(f"teach: {type(exc).__name__}: {exc}", file=err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
