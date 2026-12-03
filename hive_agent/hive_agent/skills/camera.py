"""The camera skills: capture_image(area_id) and inspect_area(area_id, object_query{label}). Read-only.

capture_image  check_fresh -> snapshot -> store_image (runs/<run_id>/images/<attempt_id>.png) -> report
               result {image_ref}; observation {kind: image, entity_id: "image:<area>", area_id, attrs{image_ref}}
inspect_area   check_fresh -> snapshot -> store_image -> detect -> report
               detect: crop to the taught area polygon -> HSV of the label's profile -> open/close -> contours ->
               blobs >= min_blob_fraction x the polygon's pixel area; location = the smallest taught polygon of this
               robot holding the blob's floor contact point (bottom-centre); ids = label + index, left to right
               result {found: [ids]}; observations object_seen {entity_id, area_id, label, location_id,
               attrs{profile, confidence, centroid_px, area_px}} or object_absent {entity_id "<area>:<label>",
               area_id, label}. With a floor teach of this robot (teach.floors, A11) on the body's camera at the
               snapshot's size, attrs also hold xy_m (the floor contact point through H, arena metres) and
               xy_sigma_m (H's local metres per pixel x sqrt(rms^2 + 1 px^2)); none for a point at or above the
               horizon. Without one they are left out, never guessed.
Both refuse a frame without contrast (IMAGE_UNUSABLE, e.g. a blackout): an unusable frame is never reported as an
image, nor as "nothing there". Keys as hive fake_world.py execute.

A13: an area holds only in the camera pose epoch it was taught in (skills/camera_pose.py). From another epoch, or
when the epoch is unknown, both refuse camera_moved at precheck, at plan time and on the stored frame; the fleet
report shows them camera_moved while no taught area of the robot holds (the areas list still lists what is
taught). A floor teach of another epoch gives no xy_m."""
import hashlib
import re

import cv2
import numpy as np

from hive_agent.core.outcome import Outcome

from . import camera_pose, vision
from .base import AREA_NOT_TAUGHT, IMAGE_UNUSABLE, SENSOR_STALE, Skill, StepFailure, Verdict
from .camera_pose import CAMERA_MOVED
from .floor import sigma_m, to_floor

_ID = re.compile(r"[a-z][a-z0-9_]*")


def _id_problem(params, key):
    value = params.get(key)
    return None if isinstance(value, str) and _ID.fullmatch(value) else f"{key} must be an id, got {value!r}"


class _CameraSkill(Skill):
    requires = ("camera",)
    report_list = "areas"

    def listed(self, env, view, health):
        if env.sensor("camera") is None:
            return ()
        return self._taught_ids(env, view.teach.areas, lambda area_id: self._area_problem(env, view, area_id))

    def taught_problem(self, env, view, params):
        area_id = params["area_id"]
        return self._area_problem(env, view, area_id) or self._epoch_problem(env, view, area_id)

    def ready_problem(self, env, view, error, health):
        problem = self._sensor_setup_problem(env)
        if problem is not None:
            return problem
        if error is not None:
            return "not_ready", f"arena: {error}"
        return self._moved_problem(env, view) or self._stale_problem(env, health)

    def _moved_problem(self, env, view):
        """camera_moved when this robot has taught areas on its camera and none of them holds in the current camera
        pose epoch (a goal could name none of them); None when one holds or none is taught (nothing to refuse)."""
        listed = sorted(self.listed(env, view, None))
        problems = [self._epoch_problem(env, view, area_id) for area_id in listed]
        if not problems or any(problem is None for problem in problems):
            return None
        return CAMERA_MOVED, f"none of {len(listed)} taught area(s) holds: {problems[0][1]}"

    @staticmethod
    def _epoch_problem(env, view, area_id):
        """(camera_moved, why) when the taught area does not hold in the robot's current camera pose epoch."""
        taught = view.teach.area(area_id, env.robot_id).camera_epoch
        current = camera_pose.read(env.runs_dir, env.profile, env.robot_id)
        if camera_pose.holds(taught, current):
            return None
        return CAMERA_MOVED, camera_pose.moved_message(f"area {area_id}", taught, current, env.robot_id)

    def _area_holds(self, run, step_id):
        """The area of the goal is still taught on the body's camera and holds in the current epoch, else
        StepFailure (the car moved since acceptance: never a frame read through a polygon of another pose)."""
        area_id = run.params["area_id"]
        problem = self._area_problem(run.env, run.view, area_id) or self._epoch_problem(run.env, run.view, area_id)
        if problem is not None:
            raise StepFailure(problem[0], problem[1], step_id)

    @staticmethod
    def _area_problem(env, view, area_id):
        """The area half of taught_problem (no other param): taught for this robot, on the body's camera."""
        area = view.teach.area(area_id, env.robot_id)
        if area is None:
            return AREA_NOT_TAUGHT, (f"area {area_id} is not taught for {env.robot_id} on profile "
                                     f"{env.profile}: hive-agent teach area {env.robot_id} {area_id}")
        sid, topic = env.sensor("camera")[:2]
        if (area.sensor, area.topic) != (sid, topic):
            return AREA_NOT_TAUGHT, f"area taught on {area.sensor} {area.topic}, the body's camera is {sid} {topic}"
        return None

    def _image_steps(self, run):
        self._area_holds(run, None)
        return self.sensor_steps(run, "camera", [("snapshot", "snapshot")]) + [
            {"id": "store_image", "primitive": "store_image", "args": {}}]

    async def local_step(self, run, step):
        if step.primitive != "store_image":
            return await super().local_step(run, step)
        self._area_holds(run, step.id)
        snap = run.outputs["snapshot"]
        bgr = cv2.imdecode(np.frombuffer(snap.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise StepFailure(SENSOR_STALE, "the snapshot is not a decodable image", step.id)
        std = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).std())
        floor = run.view.perception.capture_image.min_pixel_std
        if std < floor:
            raise StepFailure(IMAGE_UNUSABLE, f"frame grey-level std {std:.2f} < {floor:g}: no contrast (blackout?)",
                              step.id)
        path = run.env.runs_dir / run.run_id / "images" / f"{run.attempt_id}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(snap.data)
        run.data.update(bgr=bgr, image_path=path, image_sha256=hashlib.sha256(snap.data).hexdigest())
        run.log.write("image", path=str(path), sha256=run.data["image_sha256"], width=bgr.shape[1],
                      height=bgr.shape[0], grey_std=round(std, 2))
        return str(path)

    def _image_ok(self, run):
        path = run.data.get("image_path")
        return path is not None and path.is_file() and \
            hashlib.sha256(path.read_bytes()).hexdigest() == run.data.get("image_sha256")

    def image_ref(self, run):
        return run.data["image_path"].resolve().as_uri()


class CaptureImage(_CameraSkill):
    name = "capture_image"

    def params_problem(self, params):
        if set(params) != {"area_id"}:
            return f"params must be exactly {{area_id}}, got {sorted(params)}"
        return _id_problem(params, "area_id")

    def plan(self, run, planner, rationale):
        steps = self._image_steps(run) + [{"id": "report", "primitive": "report", "args": {}}]
        return self.make_plan(run, steps, planner, rationale)

    def verify(self, run):
        if not self._image_ok(run) or not run.outputs.get("report"):
            return Verdict("unknown", SENSOR_STALE, "no stored image")
        return Verdict("pass")

    def outcome(self, run, verdict):
        area, ref = run.params["area_id"], self.image_ref(run)
        return Outcome("succeeded", {"image_ref": ref},
                       observations=[{"kind": "image", "entity_id": f"image:{area}", "area_id": area,
                                      "attrs": {"image_ref": ref}}])


class InspectArea(_CameraSkill):
    name = "inspect_area"

    def params_problem(self, params):
        if set(params) != {"area_id", "object_query"}:
            return f"params must be exactly {{area_id, object_query}}, got {sorted(params)}"
        query = params["object_query"]
        if not isinstance(query, dict) or set(query) != {"label"}:
            return f"object_query must be exactly {{label}}, got {query!r}"
        return _id_problem(params, "area_id") or _id_problem(query, "label")

    def taught_problem(self, env, view, params):
        problem = super().taught_problem(env, view, params)
        if problem is not None:
            return problem
        label = params["object_query"]["label"]
        if view.perception.inspect_area.profile_for(label) is None:
            return "not_observable", f"no colour profile for {label} in perception.inspect_area.labels"
        return None

    def plan(self, run, planner, rationale):
        label = run.params["object_query"]["label"]
        steps = self._image_steps(run) + [
            {"id": "detect", "primitive": "detect", "args": {"area_id": run.params["area_id"], "label": label}},
            {"id": "report", "primitive": "report", "args": {}}]
        return self.make_plan(run, steps, planner, rationale)

    async def local_step(self, run, step):
        if step.primitive != "detect":
            return await super().local_step(run, step)
        p = run.view.perception.inspect_area
        area_id, label = run.params["area_id"], run.params["object_query"]["label"]
        taught = run.view.teach.areas_of(run.env.robot_id)
        if area_id not in taught:
            raise StepFailure(AREA_NOT_TAUGHT, "the area is no longer taught", step.id)
        polygon = taught[area_id].polygon_px
        min_blob = p.min_blob_fraction * vision.polygon_area_px(polygon)
        blobs = vision.find_blobs(run.data["bgr"], polygon, p.profile_for(label), kernel_px=p.morph_kernel_px,
                                  min_blob_px=min_blob)
        polygons = {aid: entry.polygon_px for aid, entry in taught.items()}
        h, rms, note = self._floor(run, run.data["bgr"])
        found = []
        for k, blob in enumerate(blobs, 1):
            location = vision.locate(blob.contact_px, polygons) or area_id
            item = {"id": f"{label}_{k}", "blob": blob, "location_id": location}
            xy = to_floor(h, blob.contact_px) if h is not None else None
            sigma = sigma_m(h, blob.contact_px, rms) if xy is not None else None
            if xy is not None and sigma is not None:
                item.update(xy_m=[round(xy[0], 3), round(xy[1], 3)], xy_sigma_m=round(sigma, 4))
            found.append(item)
        run.log.write("detect", area_id=area_id, label=label, min_blob_px=round(min_blob, 1), floor=note,
                      blobs=[{"id": f["id"], "centroid_px": list(f["blob"].centroid_px),
                              "contact_px": list(f["blob"].contact_px), "area_px": f["blob"].area_px,
                              "confidence": f["blob"].confidence, "location_id": f["location_id"],
                              **{k: f[k] for k in ("xy_m", "xy_sigma_m") if k in f}} for f in found])
        return found

    @staticmethod
    def _floor(run, bgr):
        """(H, rms_px, note): this robot's floor teach when it holds for this frame, else (None, None, why not)."""
        rid = run.env.robot_id
        taught = run.view.teach.floor(rid)
        if taught is None:
            return None, None, f"no floor teach for {rid}: no xy_m"
        sid, topic = run.env.sensor("camera")[:2]
        if (taught.sensor, taught.topic) != (sid, topic):
            return None, None, (f"the floor was taught on {taught.sensor} {taught.topic}, the body's camera is "
                                f"{sid} {topic}: no xy_m")
        current = camera_pose.read(run.env.runs_dir, run.env.profile, rid)
        if not camera_pose.holds(taught.camera_epoch, current):
            return None, None, camera_pose.moved_message(f"the floor of {rid}", taught.camera_epoch, current,
                                                         rid) + ": no xy_m"
        height, width = bgr.shape[:2]
        if (taught.image.width, taught.image.height) != (width, height):
            return None, None, (f"the snapshot is {width}x{height}, the floor was taught on "
                                f"{taught.image.width}x{taught.image.height}: no xy_m")
        return taught.h_px_to_m, taught.rms_px, f"teach.floors.{rid} (RMS {taught.rms_px:.2f} px)"

    def verify(self, run):
        if not self._image_ok(run) or not isinstance(run.outputs.get("detect"), list) or not run.outputs.get("report"):
            return Verdict("unknown", SENSOR_STALE, "no detection on a stored image")
        return Verdict("pass")

    def outcome(self, run, verdict):
        area, label = run.params["area_id"], run.params["object_query"]["label"]
        found = run.outputs["detect"]
        if not found:
            obs = [{"kind": "object_absent", "entity_id": f"{area}:{label}", "area_id": area, "label": label}]
        else:
            obs = [{"kind": "object_seen", "entity_id": f["id"], "area_id": area, "label": label,
                    "location_id": f["location_id"],
                    "attrs": {"profile": label, "confidence": f["blob"].confidence,
                              "centroid_px": list(f["blob"].centroid_px), "area_px": f["blob"].area_px,
                              **{k: f[k] for k in ("xy_m", "xy_sigma_m") if k in f}}}
                   for f in found]
        return Outcome("succeeded", {"found": [f["id"] for f in found]}, observations=obs)
