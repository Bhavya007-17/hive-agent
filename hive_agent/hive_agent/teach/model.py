"""The two sections of arena/arena.<profile>.yaml (hive.arena.v1) the agent may read: `perception` and `teach`.

Everything else in an arena file (boundary, walls, obstacles, blocks, zone rectangles, start poses) is, on the
laptop, the emulator's world truth: no agent code reads it. scripts/arena.py validates these two sections with
this module, so the agent and the lint judge them the same way.

perception  the thresholds of the skills on this profile, a policy of ours (scan_route votes and margin, the HSV
            profiles of inspect_area, the freshness bound of check_fresh, the flat-frame floor of an image, the
            arrival tolerance and nav timeouts of navigate_to, map_area's areas, coverage target and candidate
            policy).
teach       regions taught by `hive-agent teach` on this profile's sensors: routes.<route_id>.<robot_id> (a scan
            region and its empty-corridor baseline), areas.<area_id>.<robot_id> (an image polygon) and
            places.<location_id>.<robot_id> (a map pose, the SLAM epoch it holds in, the map it was taught on). An
            entry names the profile it was taught on; another profile's entry is refused (teach data is never copied
            between profiles). Laptop entries are `emulated` (taught on the emulator), desktop entries `observed`.
"""
import math
import re
from typing import Annotated, Literal, Optional, Union

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr, \
    ValidationError, field_validator, model_validator

from hive_agent.skills.step_plan import MAX_NAV_TIMEOUT_MS
from hive_agent.skills.vision import HsvProfile

ID_RE = re.compile(r"[a-z][a-z0-9_]*")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
TEACH_EVIDENCE = {"laptop": "emulated", "desktop": "observed"}


class ArenaDataError(ValueError):
    """A perception or teach section that does not validate."""


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("must be a finite number")
    return value


Number = Annotated[Union[StrictInt, StrictFloat], AfterValidator(_finite)]
PositiveNumber = Annotated[Number, Field(gt=0)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _id(value, what="id"):
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise ValueError(f"{what} {value!r} must match ^{ID_RE.pattern}$")
    return value


# ------------------------------------------------------------------ perception


class Freshness(_Strict):
    """check_fresh waits at most periods / the sensor's rate_hz (body) for one new message."""

    periods: PositiveNumber


class ScanRouteParams(_Strict):
    scans: StrictInt = Field(ge=1)
    baseline_scans: StrictInt = Field(ge=1)  # teach's route baseline; its self-check classifies the first `scans`
    blocked_votes: StrictInt = Field(ge=1)
    min_points: StrictInt = Field(ge=1)
    margin_m: PositiveNumber

    @model_validator(mode="after")
    def _votes(self):
        if self.blocked_votes > self.scans:
            raise ValueError(f"blocked_votes {self.blocked_votes} > scans {self.scans}")
        if self.baseline_scans < self.scans:
            raise ValueError(f"baseline_scans {self.baseline_scans} < scans {self.scans} (the teach self-check "
                             f"classifies the first scans of them)")
        return self


class HsvProfileModel(_Strict):
    hue: list[list[StrictInt]] = Field(min_length=1)
    s_min: StrictInt
    v_min: StrictInt

    @model_validator(mode="after")
    def _valid(self):
        self.to_profile()
        return self

    def to_profile(self):
        return HsvProfile(hue=tuple(tuple(b) for b in self.hue), s_min=self.s_min, v_min=self.v_min)


class InspectAreaParams(_Strict):
    hsv_profiles: dict[StrictStr, HsvProfileModel] = Field(min_length=1)
    labels: dict[StrictStr, StrictStr] = Field(min_length=1)  # object label -> hsv profile name
    morph_kernel_px: StrictInt = Field(ge=1)
    min_blob_fraction: Annotated[Number, Field(gt=0, lt=1)]  # of the taught area polygon's pixel area

    @model_validator(mode="after")
    def _labels(self):
        for name in self.hsv_profiles:
            _id(name, "hsv profile")
        for label, name in self.labels.items():
            _id(label, "label")
            if name not in self.hsv_profiles:
                raise ValueError(f"label {label!r} names hsv profile {name!r}, which is not defined")
        return self

    def profile_for(self, label):
        """The HsvProfile of an object label, None when this profile has no colour for it."""
        name = self.labels.get(label)
        return None if name is None else self.hsv_profiles[name].to_profile()


class CaptureImageParams(_Strict):
    min_pixel_std: Annotated[Number, Field(ge=0)]  # a frame whose grey levels vary less is unusable (blackout)


class NavigateToParams(_Strict):
    """navigate_to's arrival tolerance (the read map pose against the taught place) and its two nav timeouts."""

    arrival_xy_m: PositiveNumber
    arrival_yaw_rad: Annotated[Number, Field(gt=0, le=math.pi)]
    path_timeout_ms: StrictInt = Field(gt=0, le=MAX_NAV_TIMEOUT_MS)
    nav_timeout_ms: StrictInt = Field(gt=0, le=MAX_NAV_TIMEOUT_MS)


class NavigateToTrackedParams(_Strict):
    """navigate_to on a tracked pose (A10, docs/TRACKING.md). arrived = arrival_updates consecutive fresh pose
    updates inside arrival_xy_m / arrival_yaw_rad of the taught place, read after Nav2's success. The peer localizer
    (scripts/track_params.py) reads coast_scans (the track coasts this many observer scan periods, then it is lost),
    sigma_max_m (the position sigma bound of ok) and the confirm drive (confirm_v_mps for confirm_s, a timed_move
    inside the guard's 3 s timed input)."""

    arrival_xy_m: PositiveNumber
    arrival_yaw_rad: Annotated[Number, Field(gt=0, le=math.pi)]
    arrival_updates: StrictInt = Field(ge=1)
    coast_scans: StrictInt = Field(ge=1)
    sigma_max_m: PositiveNumber
    confirm_v_mps: PositiveNumber
    confirm_s: Annotated[Number, Field(gt=0, le=3.0)]
    path_timeout_ms: StrictInt = Field(gt=0, le=MAX_NAV_TIMEOUT_MS)
    nav_timeout_ms: StrictInt = Field(gt=0, le=MAX_NAV_TIMEOUT_MS)


class MapAreaBox(_Strict):
    """An axis-aligned map-frame area map_area may be asked to map (metres)."""

    x_min: Number
    y_min: Number
    x_max: Number
    y_max: Number

    @model_validator(mode="after")
    def _ordered(self):
        if not (self.x_max > self.x_min and self.y_max > self.y_min):
            raise ValueError(f"an area needs x_max > x_min and y_max > y_min, not {self.as_dict()}")
        return self

    def as_dict(self):
        return {"x_min": self.x_min, "y_min": self.y_min, "x_max": self.x_max, "y_max": self.y_max}


class MapAreaParams(_Strict):
    """map_area's areas and policy: the coverage target and time budget, how frontier candidates are made and
    rejected (skills/mapping/candidates.py), how many get a path_check per round, the back-off speed, the nav
    timeouts. sensing_range_m is the range the map grows to from a pose (slam_toolbox's max_laser_range)."""

    areas: dict[str, MapAreaBox] = Field(min_length=1)
    coverage_target: Annotated[Number, Field(gt=0, le=1)]
    time_budget_s: Annotated[Number, Field(gt=0, le=600)]
    min_frontier_m: PositiveNumber
    segment_m: PositiveNumber
    standoff_m: PositiveNumber
    margin_m: Annotated[Number, Field(ge=0)]
    clearance_m: Annotated[Number, Field(ge=0)]
    failed_radius_m: PositiveNumber
    new_evidence_cells: StrictInt = Field(ge=1)
    max_probes: StrictInt = Field(ge=1, le=24)
    region_min_m2: PositiveNumber
    sensing_range_m: PositiveNumber
    backoff_speed_mps: PositiveNumber
    path_timeout_ms: StrictInt = Field(gt=0, le=MAX_NAV_TIMEOUT_MS)
    nav_timeout_ms: StrictInt = Field(gt=0, le=MAX_NAV_TIMEOUT_MS)

    @field_validator("areas")
    @classmethod
    def _area_ids(cls, areas):
        for area_id in areas:
            _id(area_id, "area id")
        return areas

    @model_validator(mode="after")
    def _room_inside_the_margin(self):
        for area_id, box in self.areas.items():
            if min(box.x_max - box.x_min, box.y_max - box.y_min) <= 2 * self.margin_m:
                raise ValueError(f"area {area_id}: nothing is left inside margin_m {self.margin_m}")
        return self

    def area(self, area_id):
        return self.areas.get(area_id)


class Perception(_Strict):
    freshness: Freshness
    scan_route: ScanRouteParams
    inspect_area: InspectAreaParams
    capture_image: CaptureImageParams
    navigate_to: Optional[NavigateToParams] = None  # absent: navigate_to is not ready on this profile
    navigate_to_tracked: Optional[NavigateToTrackedParams] = None  # absent: not ready for a tracked body
    map_area: Optional[MapAreaParams] = None  # absent: map_area is not ready on this profile


# ------------------------------------------------------------------ teach


class ScanGeometry(_Strict):
    angle_min_rad: Number
    angle_increment_rad: PositiveNumber
    beams: StrictInt = Field(ge=1)


class _Entry(_Strict):
    profile: Literal["laptop", "desktop"]
    evidence: Literal["emulated", "observed"]
    taught_at: StrictStr = Field(min_length=1)
    sensor: StrictStr
    topic: StrictStr = Field(pattern=r"^/[A-Za-z0-9_/]+$")


class RouteTeach(_Entry):
    """A scan region (bearing range in the scan's own frame, counter-clockwise from the first to the second
    bearing, wrapping through +-180 when the first is larger; distance range) and its baseline: per region beam
    the median range of baseline_scans empty-route scans, None where the beam had no return."""

    bearing_deg: tuple[Number, Number]
    distance_m: tuple[Number, Number]
    scan: ScanGeometry
    beams: tuple[StrictInt, ...] = Field(min_length=1)
    baseline_m: tuple[Optional[Number], ...]
    baseline_scans: StrictInt = Field(ge=1)
    record: StrictStr = Field(min_length=1)
    record_sha256: StrictStr

    @model_validator(mode="after")
    def _consistent(self):
        if not all(-180 <= b <= 180 for b in self.bearing_deg):
            raise ValueError(f"bearing_deg {self.bearing_deg} must lie in [-180, 180]")
        lo, hi = self.distance_m
        if not 0 <= lo < hi:
            raise ValueError(f"distance_m {self.distance_m} must be [min, max] with 0 <= min < max")
        if len(self.beams) != len(self.baseline_m):
            raise ValueError(f"{len(self.beams)} beams but {len(self.baseline_m)} baseline values")
        if len(set(self.beams)) != len(self.beams) or not all(0 <= b < self.scan.beams for b in self.beams):
            raise ValueError(f"beams must be distinct indices in [0, {self.scan.beams})")
        if any(v is not None and v <= 0 for v in self.baseline_m):
            raise ValueError("a baseline range must be > 0 (None for no return)")
        if not SHA256_RE.fullmatch(self.record_sha256):
            raise ValueError("record_sha256 must be 64 lower-case hex digits")
        return self


class ImageRef(_Strict):
    width: StrictInt = Field(ge=1)
    height: StrictInt = Field(ge=1)
    path: StrictStr = Field(min_length=1)
    sha256: StrictStr

    @field_validator("sha256")
    @classmethod
    def _sha(cls, value):
        if not SHA256_RE.fullmatch(value):
            raise ValueError("sha256 must be 64 lower-case hex digits")
        return value


class AreaTeach(_Entry):
    """A polygon in image space (pixels, x right, y down) on the snapshot it was drawn on."""

    image: ImageRef
    polygon_px: tuple[tuple[Number, Number], ...] = Field(min_length=3)

    @model_validator(mode="after")
    def _inside(self):
        for x, y in self.polygon_px:
            if not (0 <= x <= self.image.width - 1 and 0 <= y <= self.image.height - 1):
                raise ValueError(f"vertex ({x:g}, {y:g}) is outside the {self.image.width}x{self.image.height} image")
        from hive_agent.skills.vision import polygon_area_px
        if polygon_area_px(self.polygon_px) <= 0:
            raise ValueError("the polygon has no area")
        return self


class Pose2D(_Strict):
    x: Number
    y: Number
    yaw: Annotated[Number, Field(ge=-math.pi, le=math.pi)]


class MapRef(_Strict):
    """The map a place was taught on, as map_saver wrote it (<id>.pgm beside <id>.yaml): evidence for the
    operator. The agent never reads it; the epoch is what ties a place to a SLAM session."""

    id: StrictStr = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    path: StrictStr = Field(min_length=1)
    sha256: StrictStr

    @field_validator("sha256")
    @classmethod
    def _sha(cls, value):
        if not SHA256_RE.fullmatch(value):
            raise ValueError("sha256 must be 64 lower-case hex digits")
        return value


class PlaceTeach(_Entry):
    """A map pose of the robot at a location, read from /hive/robot_pose, and the SLAM epoch it is valid in. Noted
    "tracked" (A10): the pose was the peer localizer's, the map is its static map, the epoch the observer's."""

    frame_id: Literal["map"]
    pose: Pose2D
    epoch: StrictInt = Field(ge=0)
    map: MapRef
    note: Optional[Literal["tracked"]] = None


class Teach(_Strict):
    routes: dict[StrictStr, dict[StrictStr, RouteTeach]] = Field(default_factory=dict)
    areas: dict[StrictStr, dict[StrictStr, AreaTeach]] = Field(default_factory=dict)
    places: dict[StrictStr, dict[StrictStr, PlaceTeach]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ids(self):
        for section in (self.routes, self.areas, self.places):
            for sid, robots in section.items():
                _id(sid)
                for rid in robots:
                    _id(rid, "robot id")
        return self

    def route(self, route_id, robot_id):
        return self.routes.get(route_id, {}).get(robot_id)

    def area(self, area_id, robot_id):
        return self.areas.get(area_id, {}).get(robot_id)

    def areas_of(self, robot_id):
        """area id -> AreaTeach of every area taught for robot_id."""
        return {aid: robots[robot_id] for aid, robots in self.areas.items() if robot_id in robots}

    def place(self, location_id, robot_id):
        return self.places.get(location_id, {}).get(robot_id)


# ------------------------------------------------------------------ parsing


def _errors(exc):
    return "; ".join(f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}" for e in exc.errors())


def parse_perception(data):
    """The Perception of a `perception` section. ArenaDataError when it does not validate."""
    try:
        return Perception.model_validate(data)
    except ValidationError as exc:
        raise ArenaDataError(f"perception: {_errors(exc)}") from None


def parse_teach(data, profile):
    """The Teach of a `teach` section (None = nothing taught) for profile. ArenaDataError when it does not validate
    or holds an entry of another profile or with the wrong evidence class."""
    if profile not in TEACH_EVIDENCE:
        raise ValueError(f"profile must be laptop or desktop, got {profile!r}")
    try:
        teach = Teach.model_validate(data if data is not None else {})
    except ValidationError as exc:
        raise ArenaDataError(f"teach: {_errors(exc)}") from None
    problems = []
    for kind, section in (("routes", teach.routes), ("areas", teach.areas), ("places", teach.places)):
        for sid, robots in section.items():
            for rid, entry in robots.items():
                where = f"teach.{kind}.{sid}.{rid}"
                if entry.profile != profile:
                    problems.append(f"{where}: taught on profile {entry.profile}, this is the {profile} arena "
                                    f"(teach data is never copied between profiles: re-teach)")
                if entry.evidence != TEACH_EVIDENCE[profile]:
                    problems.append(f"{where}: evidence {entry.evidence}, a {profile} entry must be "
                                    f"{TEACH_EVIDENCE[profile]}")
    if problems:
        raise ArenaDataError("; ".join(problems))
    return teach
