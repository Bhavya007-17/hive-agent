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

Without --bearing / --polygon the values are asked on a terminal. Everything goes to runs/teach/<profile>/<robot>/
and to arena/arena.<profile>.yaml of the active profile only (HIVE_FLEET): laptop teach data is `emulated`,
desktop teach data `observed`, and an arena never takes another profile's entries. Route and area ids must be ids
of the arena file (only the ids are read). Exit status: 0 ok, 1 refused, 2 usage error."""
import argparse
import asyncio
import datetime as dt
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from hive_agent.body import BodyLoadError, load_body
from hive_agent.body.strict_yaml import StrictYamlError, load_yaml_strict
from hive_agent.skills import reading, scan_classify as sc
from hive_agent.skills.vision import polygon_area_px

from . import model, plot, store

DEFAULT_TIMEOUT_MS = 3000
PROFILES = ("laptop", "desktop")


class TeachError(Exception):
    """A refusal: printed as `teach: <message>`, exit status 1."""


class _Usage(Exception):
    pass


def _parser():
    parser = argparse.ArgumentParser(prog="hive-agent teach", description="Teach route regions and image areas.")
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
        asyncio.run(_route(ctx) if args.what == "route" else _area(ctx))
    except TeachError as exc:
        print(f"teach: {exc}", file=err)
        return 1
    except Exception as exc:  # noqa: BLE001 - a car or file error is a refusal with its text, not a traceback
        print(f"teach: {type(exc).__name__}: {exc}", file=err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
