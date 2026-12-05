"""The perception node's logic without ROS (B2): frames in, state / detections / track out.

The node (hive_car_stack/perception_node.py) hands every colour frame, registered depth frame and camera_info here
and calls state(), detect() and track_*(). Frames:

- newest only: the last COLOUR_KEEP colour frames and DEPTH_KEEP depths; the newest colour frame pairs with the depth
  nearest its stamp, at most one colour period (1 / camera.rate_hz) away, else it is not processed; a closer depth
  arriving later re-pairs it (a colour frame usually lands before its own depth);
- registered: the registered depth's camera_info must give the colour image's frame and size (params image) and
  the depth image that size, else every answer carries the error and detect refuses (no range from a depth that is
  not the colour image's);
- fps: paired frames processed per second over the last FPS_WINDOW_S; frame_age_s: now - the colour stamp (the
  two clocks are the car's and this machine's; their offset is in the age).

detect(text): color.parse_query, then pipeline.run_query on the newest pair; every detection carries the frame's
stamp; the colour frame, the depth used and an annotated copy are saved under runs_dir with the result. track
start(id): a detection of the last DETECTIONS_KEEP detect answers seeds the tracker on that answer's frame; each
processed frame updates it; every reseed_s the detector runs the track's query on the newest frame and re-seeds it
(track.Tracker.reseed). While tracking, state carries the box, its range and bearing at frame rate.

describe(query, id_prefix): a vision model's words about the colour frame of that detect answer (id_prefix), else
the newest pair's (describe.describe_frame: a hint, never a measurement); state's scene_model names the model, None
without one. One description at a time; the frames and the detector are never held while the model answers.
"""
from __future__ import annotations

import collections
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import color, describe as scene, pipeline
from .depth import Intrinsics, bearing_deg, box_depth, depth_to_metres, xyz_cam
from .track import Tracker

SCHEMA_STATE = "hive.perception-state.v1"
SCHEMA_DETECT = "hive.perception-detect.v1"
DEPTH_KEEP = 8
COLOUR_KEEP = 4
DETECTIONS_KEEP = 20
FPS_WINDOW_S = 2.0


def decode_image(data, encoding: str, width: int, height: int, step: int, is_bigendian: bool) -> np.ndarray:
    """An RGB uint8 image (rgb8 / bgr8) or a depth array (16UC1 / mono16 uint16, 32FC1 float32) from Image fields."""
    buf = np.frombuffer(data, np.uint8)   # bytes or rclpy's array.array('B'): no copy
    if encoding in ("rgb8", "bgr8"):
        img = buf.reshape(height, step)[:, :width * 3].reshape(height, width, 3)
        return np.ascontiguousarray(img[..., ::-1] if encoding == "bgr8" else img)
    if encoding in ("16UC1", "mono16", "32FC1"):
        dtype = np.dtype(np.uint16 if encoding != "32FC1" else np.float32).newbyteorder(">" if is_bigendian else "<")
        size = dtype.itemsize
        return buf.reshape(height, step)[:, :width * size].copy().view(dtype).reshape(height, width).astype(
            dtype.newbyteorder("="))
    raise ValueError(f"image encoding {encoding!r} is not rgb8, bgr8, 16UC1, mono16 or 32FC1")


def config_of(params: dict) -> pipeline.Config:
    return pipeline.Config(**params["config"])


class PerceptionCore:
    def __init__(self, params: dict, detector, *, clock=time.time, rng=None, vlm=None):
        self.params, self.detector, self.clock = params, detector, clock
        self.vlm = vlm                      # describe.OllamaVlm (or a test's fake); None: no scene descriptions
        self._describing = threading.Lock()  # one description at a time (the model's GPU)
        self.cfg = config_of(params)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        image = params["image"]
        self.frame_id, self.size = image["frame_id"], (image["width"], image["height"])
        self.max_skew_s = 1.0 / float(image["rate_hz"])
        tr = params["tracker"]
        self.tracker = Tracker(tr["kind"], tr["reseed_s"], tr["min_iou"])
        self.out_dir = Path(params["runs_dir"])
        self._frames = threading.Lock()     # colour, depths, info, pair, stats
        self._work = threading.Lock()       # the detector and the tracker
        self._colours = collections.deque(maxlen=COLOUR_KEEP)  # (stamp, rgb)
        self._depths = collections.deque(maxlen=DEPTH_KEEP)    # (stamp, depth metres)
        self._info = None                   # Intrinsics
        self._pair = None                   # (colour stamp, rgb, depth, skew)
        self._processed = collections.deque()  # wall times of processed pairs
        self._unpaired = 0
        self._seq = 0
        self._answers = collections.OrderedDict()  # detect id prefix -> (query, rgb, depth, stamp, detections)
        self._track = None                  # {"id", "query", "label"}
        self._track_frame = None
        self._vo = None                     # B3: the newest visual odometry info (see on_vo)

    # --- frames -------------------------------------------------------------------------------------------------

    def on_info(self, width, height, k, frame_id) -> None:
        with self._frames:
            self._info = Intrinsics.from_k(width, height, k, frame_id)

    def on_depth(self, stamp: float, raw: np.ndarray) -> bool:
        """Store a depth frame; True when it gave a newer pair or a closer depth for the newest colour frame."""
        depth_m = depth_to_metres(raw, self.params["image"]["depth_encoding"])
        with self._frames:
            self._depths.append((stamp, depth_m))
            return self._try_pair()

    def on_color(self, stamp: float, rgb: np.ndarray) -> bool:
        """Store a colour frame; True when it paired (a new pair to process)."""
        with self._frames:
            self._colours.append((stamp, rgb))
            paired = self._try_pair()
            if not paired:
                self._unpaired += 1
            return paired

    def _try_pair(self) -> bool:
        """The newest colour frame with a depth within one colour period, with its nearest depth. A colour frame
        often arrives before its own depth (the aligned depth is computed after it): it pairs with an older depth
        first and is re-paired, without counting a frame twice, when a closer depth lands. Call with _frames held."""
        if not self._depths:
            return False
        for c_stamp, rgb in reversed(self._colours):
            d_stamp, depth_m = min(self._depths, key=lambda item: abs(item[0] - c_stamp))
            skew = abs(d_stamp - c_stamp)
            if skew <= self.max_skew_s:
                break
        else:
            return False
        current = self._pair
        if current is not None and c_stamp < current[0]:
            return False
        if current is not None and c_stamp == current[0]:
            if skew >= current[3]:
                return False
            self._pair = (c_stamp, rgb, depth_m, skew)
            return True
        self._pair = (c_stamp, rgb, depth_m, skew)
        now = self.clock()
        self._processed.append(now)
        while self._processed and now - self._processed[0] > FPS_WINDOW_S:
            self._processed.popleft()
        return True

    def on_vo(self, stamp: float, lost: bool, inliers: int, matches: int, features: int) -> None:
        """B3: the newest rgbd_odometry info (rtabmap_msgs/OdomInfo of /hive/vo/odom_info), kept for the state."""
        with self._frames:
            self._vo = {"stamp": stamp, "received": self.clock(), "lost": bool(lost), "inliers": int(inliers),
                        "matches": int(matches), "features": int(features)}

    def vo_state(self, now: float) -> dict | None:
        """B3: {ok, lost, inliers, matches, features, frame_stamp, age_s} of the newest VO info, None before any. ok:
        not lost and received within the VO's stale bound (behavior.vo_stale_periods colour frame periods)."""
        with self._frames:
            vo = self._vo
        if vo is None:
            return None
        stale = (self.params.get("vo") or {}).get("stale_s")
        age = now - vo["received"]
        return {"ok": (not vo["lost"]) and stale is not None and age <= stale, "lost": vo["lost"],
                "inliers": vo["inliers"], "matches": vo["matches"], "features": vo["features"],
                "frame_stamp": round(vo["stamp"], 3), "age_s": round(age, 3)}

    def registration_error(self) -> str | None:
        """Why the depth is not registered to the colour image, or None."""
        with self._frames:
            info, pair = self._info, self._pair
        if info is None:
            return "no camera_info of the registered depth yet"
        if info.frame_id != self.frame_id or (info.width, info.height) != self.size:
            return (f"the depth's camera_info is frame {info.frame_id!r} {info.width}x{info.height}, the colour image "
                    f"is {self.frame_id!r} {self.size[0]}x{self.size[1]}: the depth is not registered to it")
        if pair is not None:
            rgb, depth_m = pair[1], pair[2]
            if rgb.shape[1::-1] != self.size or depth_m.shape[::-1] != self.size:
                return (f"colour {rgb.shape[1]}x{rgb.shape[0]} and depth {depth_m.shape[1]}x{depth_m.shape[0]} "
                        f"images, camera_info {self.size[0]}x{self.size[1]}: not one registered size")
        return None

    def _fps(self) -> float:
        p = self._processed
        if len(p) < 2 or p[-1] - p[0] <= 0:
            return 0.0
        return round((len(p) - 1) / (p[-1] - p[0]), 2)

    def newest_pair(self):
        with self._frames:
            return self._pair, self._info

    # --- state --------------------------------------------------------------------------------------------------

    def state(self) -> dict:
        now = self.clock()
        pair, info = self.newest_pair()
        with self._frames:
            fps, unpaired = self._fps(), self._unpaired
        b = self.params["backend"]
        out = {"schema": SCHEMA_STATE, "stamp": round(now, 3), "robot_id": self.params["robot_id"],
               "backend": b["name"], "emulated": b["emulated"], "fps": fps, "unpaired_frames": unpaired,
               "frame_stamp": None, "frame_age_s": None, "pair_skew_s": None, "error": None,
               "floor": None, "sanity": None, "free": None, "corridor_clear_m": None, "track": self.track_state(),
               "vo": self.vo_state(now), "scene_model": getattr(self.vlm, "model", None)}
        error = self.registration_error()
        if pair is None:
            out["error"] = error or "no colour + depth pair yet"
            return out
        stamp, _, depth_m, skew = pair
        out.update(frame_stamp=round(stamp, 3), frame_age_s=round(now - stamp, 3), pair_skew_s=round(skew, 4))
        if error:
            out["error"] = error
            return out
        found = pipeline.depth_state(depth_m, info, self.cfg, self.rng)
        out.update(floor=found["floor"], sanity=found["sanity"], free=found["free"],
                   corridor_clear_m=None if found["free"] is None else found["free"]["corridor_clear_m"])
        return out

    # --- detect -------------------------------------------------------------------------------------------------

    def detect(self, text) -> dict:
        t0 = time.monotonic()
        query = color.parse_query(text)          # ValueError for a bad query: the node answers ok false
        error = self.registration_error()
        pair, info = self.newest_pair()
        if error or pair is None:
            raise RuntimeError(error or "no colour + depth pair yet")
        stamp, rgb, depth_m, skew = pair
        with self._work:
            self._seq += 1
            prefix = f"d{self._seq}"
            passed, rejected = pipeline.run_query(query, rgb, depth_m, info, self.detector, self.cfg, prefix)
        for det in passed + rejected:
            det["frame_stamp"] = round(stamp, 3)
        b = self.params["backend"]
        result = {"schema": SCHEMA_DETECT, "robot_id": self.params["robot_id"], "query": query.text,
                  "noun": query.noun, "colour": query.colour, "backend": b["name"], "weights": b["weights"],
                  "emulated": b["emulated"], "frame_stamp": round(stamp, 3),
                  "frame_age_s": round(self.clock() - stamp, 3), "pair_skew_s": round(skew, 4),
                  "detections": passed, "rejected": rejected, "id_prefix": prefix}
        with self._frames:
            self._answers[prefix] = (query, rgb, depth_m, stamp, {d["id"]: d for d in passed})
            while len(self._answers) > DETECTIONS_KEEP:
                self._answers.popitem(last=False)
        result["image"] = self._save(prefix, query, rgb, depth_m, passed, rejected)
        result["latency_ms"] = round((time.monotonic() - t0) * 1000, 1)
        (Path(result["image"]).with_suffix(".json")).write_text(json.dumps(result, indent=1) + "\n")
        return result

    def _save(self, prefix, query, rgb, depth_m, passed, rejected) -> str:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stem = self.out_dir / f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime(self.clock()))}_{prefix}"
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        cv2.imwrite(f"{stem}.raw.png", bgr)
        cv2.imwrite(f"{stem}.depth.png", np.clip(np.rint(depth_m * 1000), 0, 65535).astype(np.uint16))
        drawn = bgr.copy()
        for dets, colour in ((rejected, (0, 0, 255)), (passed, (0, 220, 0))):
            for d in dets:
                x0, y0, x1, y1 = (int(round(v)) for v in d["bbox"])
                cv2.rectangle(drawn, (x0, y0), (x1, y1), colour, 2)
                rng = "?" if d["range_m"] is None else f"{d['range_m']:.2f}m"
                cv2.putText(drawn, f"{d['id']} {d['score']:.2f} {d['colour']['name']} {rng}", (x0, max(10, y0 - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, colour, 1, cv2.LINE_AA)
        tag = f"{query.text} [{self.params['backend']['name']}{' EMULATED' if self.params['backend']['emulated'] else ''}]"
        cv2.putText(drawn, tag, (4, drawn.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                    cv2.LINE_AA)
        cv2.imwrite(f"{stem}.png", drawn)
        return f"{stem}.png"

    # --- describe -----------------------------------------------------------------------------------------------

    def describe(self, query=None, id_prefix=None) -> dict:
        """hive.perception-describe.v1 of the colour frame detect answer id_prefix used (KeyError when it is not
        among the last DETECTIONS_KEEP answers), else of the newest pair's colour frame, with robot_id and id_prefix.
        No model, no frame, or a model that failed: text None and error says why (never an exception for that).
        The answer is saved under runs_dir as <time>_<id_prefix | newest>.scene.json."""
        if query is not None and not isinstance(query, str):
            raise ValueError("query must be a string")
        if id_prefix is not None:
            with self._frames:
                answer = self._answers.get(id_prefix)
            if answer is None:
                raise KeyError(f"no detect answer {id_prefix!r} among the last {DETECTIONS_KEEP}")
            rgb, stamp = answer[1], answer[3]
        else:
            pair, _ = self.newest_pair()
            rgb, stamp = (None, None) if pair is None else (pair[1], pair[0])
        why = (f"no vision model on this perception node (profile {self.params.get('profile')})" if self.vlm is None
               else "no colour + depth pair yet" if rgb is None else None)
        with self._describing:
            result = scene.describe_frame(self.vlm, rgb, stamp, query, why_none=why)
        result.update(robot_id=self.params["robot_id"], id_prefix=id_prefix)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        name = f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime(self.clock()))}_{id_prefix or 'newest'}.scene.json"
        (self.out_dir / name).write_text(json.dumps(result, indent=1) + "\n")
        return result

    def warm_scene_model(self, timeout_s: float):
        """(True, None) once the vision model answered one call on a black frame within timeout_s (it is loaded),
        else (False, why). The node runs it once at start, so the first look does not wait for the load."""
        if self.vlm is None:
            return False, "no vision model"
        black = np.zeros((self.size[1], self.size[0], 3), np.uint8)
        with self._describing:
            try:
                self.vlm.describe(black, "Say ok.", timeout_s=timeout_s)
            except Exception as exc:  # noqa: BLE001 - reported; each description reports its own error later
                return False, f"{type(exc).__name__}: {exc}"[:scene.ERROR_MAX]
        return True, None

    # --- track --------------------------------------------------------------------------------------------------

    def track_start(self, det_id: str) -> dict:
        with self._frames:
            found = next(((q, rgb, stamp, dets[det_id]) for q, rgb, _, stamp, dets in self._answers.values()
                          if det_id in dets), None)
        if found is None:
            raise KeyError(f"no detection {det_id!r} among the last {DETECTIONS_KEEP} detect answers")
        query, rgb, stamp, det = found
        with self._work:
            self.tracker.start(rgb, det["bbox"], time.monotonic())
            self._track = {"id": det_id, "query": query.text, "label": det["label"], "seeded_from": round(stamp, 3)}
        return self.track_state()

    def track_stop(self) -> dict:
        with self._work:
            self.tracker.stop()
            self._track = None
        return {"state": "stopped"}

    def tracking(self) -> bool:
        return self.tracker.status.state == "tracking"

    def step_track(self) -> None:
        """Update the tracker on the newest pair; re-seed it when due. Called once per processed frame."""
        pair, info = self.newest_pair()
        if pair is None or self._track is None:
            return
        stamp, rgb, depth_m, _ = pair
        with self._work:
            if self.tracker.status.state != "tracking":
                return
            if self._track_frame is not None and self._track_frame[0] == stamp:   # the same frame re-paired
                self._track_frame = (stamp, depth_m, info)
                return
            self.tracker.update(rgb)
            now = time.monotonic()
            if self.tracker.reseed_due(now) and self.tracker.status.state == "tracking":
                query = color.parse_query(self._track["query"])
                passed, _ = pipeline.run_query(query, rgb, depth_m, info, self.detector, self.cfg, "reseed")
                self.tracker.reseed(rgb, [tuple(d["bbox"]) for d in passed], now)
            self._track_frame = (stamp, depth_m, info)

    def track_state(self) -> dict | None:
        if self._track is None:
            return None
        status = self.tracker.status
        out = {**self._track, "state": status.state, "bbox": None if status.bbox is None else
               [round(v, 1) for v in status.bbox], "why": status.why, "updates": status.updates,
               "range_m": None, "bearing_deg": None, "xyz_cam": None, "frame_stamp": None}
        frame = self._track_frame
        if status.state == "tracking" and status.bbox is not None and frame is not None:
            stamp, depth_m, info = frame
            x0, y0, x1, y1 = status.bbox
            u, v = (x0 + x1) / 2, (y0 + y1) / 2
            found = box_depth(depth_m, status.bbox, self.cfg.inner_frac)
            out["frame_stamp"] = round(stamp, 3)
            out["bearing_deg"] = round(bearing_deg(u, info), 3)
            if found.z_m is not None:
                xyz = xyz_cam(u, v, found.z_m, info)
                out["xyz_cam"] = [round(c, 4) for c in xyz]
                out["range_m"] = round(float(np.linalg.norm(xyz)), 4)
        return out
