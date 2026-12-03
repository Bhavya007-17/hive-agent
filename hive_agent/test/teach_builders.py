"""Builders of arena `perception` and `teach` sections for the hive_agent.teach / skills tests (not a test module).
Robot ids are test ids, never a fleet's."""
import copy
import math

ROBOT = "rover_a"
CAMERA_ROBOT = "rover_c"
CAMERA_EPOCH = "20261202T120000Z-abc123"  # the camera pose epoch area and floor entries are taught in (A13)

PERCEPTION = {
    "freshness": {"periods": 3},
    "scan_route": {"scans": 5, "baseline_scans": 5, "blocked_votes": 3, "min_points": 3, "margin_m": 0.10},
    "inspect_area": {
        "hsv_profiles": {
            "red": {"hue": [[0, 6], [170, 179]], "s_min": 100, "v_min": 60},
            "blue": {"hue": [[100, 130]], "s_min": 100, "v_min": 60},
        },
        "labels": {"red_block": "red", "blue_block": "blue"},
        "morph_kernel_px": 3,
        "min_blob_fraction": 0.002,
    },
    "capture_image": {"min_pixel_std": 4.0},
    "navigate_to": {"arrival_xy_m": 0.2, "arrival_yaw_rad": 0.3, "path_timeout_ms": 10000, "nav_timeout_ms": 60000},
    "navigate_to_tracked": {"arrival_xy_m": 0.2, "arrival_yaw_rad": 0.5, "arrival_updates": 3, "coast_scans": 5,
                            "sigma_max_m": 0.08, "confirm_v_mps": 0.25, "confirm_s": 0.3, "path_timeout_ms": 10000,
                            "nav_timeout_ms": 60000},
    "map_area": {
        "areas": {"arena": {"x_min": 0.0, "y_min": 0.0, "x_max": 4.0, "y_max": 3.0}},
        "coverage_target": 0.95, "time_budget_s": 300, "min_frontier_m": 0.25, "segment_m": 1.0, "standoff_m": 0.5,
        "margin_m": 0.2, "clearance_m": 0.1, "failed_radius_m": 0.3, "new_evidence_cells": 10, "max_probes": 10,
        "region_min_m2": 0.05, "sensing_range_m": 8.0, "backoff_speed_mps": 0.15, "path_timeout_ms": 10000,
        "nav_timeout_ms": 60000,
    },
    "floor": {"max_reprojection_px": 2.5, "min_marks": 5,
              "mark_profile": {"hue": [[20, 35]], "s_min": 150, "v_min": 60}, "min_mark_px": 8, "min_mark_gap_px": 4},
    "search_object": {"min_blob_px": 30, "center_tol_px": 20, "step_deg": 45, "max_steps": 8, "max_center_steps": 6,
                      "turn_max_s": 1.0, "settle_s": 0.3},
    "approach_object": {"min_blob_px": 30, "center_tol_px": 20, "turn_max_s": 1.0, "settle_s": 0.3,
                        "stop_tol_before_px": 8, "stop_tol_past_px": 8, "step_s": 0.4, "slow_px": 40,
                        "min_step_s": 0.05, "max_steps": 40, "max_elapsed_s": 90},
    "camera_home": {"max_offset_px": 4.0, "min_matches": 25},
}


def perception(**changes):
    out = copy.deepcopy(PERCEPTION)
    for dotted, value in changes.items():
        node = out
        keys = dotted.split("__")
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = value
    return out


def route_entry(profile="laptop", evidence=None, beams=(10, 11, 12, 13), baseline=(1.5, 1.6, None, 1.7), **extra):
    entry = {
        "profile": profile,
        "evidence": evidence or ("emulated" if profile == "laptop" else "observed"),
        "taught_at": "2026-11-18T12:00:00+00:00",
        "sensor": "lidar",
        "topic": "/scan",
        "bearing_deg": [-170.0, -100.0],
        "distance_m": [0.5, 2.0],
        "scan": {"angle_min_rad": -3.141592653589793, "angle_increment_rad": 0.017453292519943295, "beams": 360},
        "beams": list(beams),
        "baseline_m": list(baseline),
        "baseline_scans": 5,
        "record": "runs/teach/laptop/rover_a/route_x.json",
        "record_sha256": "a" * 64,
    }
    entry.update(extra)
    return entry


def area_entry(profile="laptop", evidence=None, polygon=((10, 10), (300, 10), (300, 200), (10, 200)), **extra):
    entry = {
        "profile": profile,
        "evidence": evidence or ("emulated" if profile == "laptop" else "observed"),
        "taught_at": "2026-11-18T12:00:00+00:00",
        "sensor": "camera",
        "topic": "/camera/raw",
        "image": {"width": 320, "height": 240, "path": "runs/teach/laptop/rover_c/area_x.png", "sha256": "b" * 64},
        "polygon_px": [list(p) for p in polygon],
        "camera_epoch": CAMERA_EPOCH,
    }
    entry.update(extra)
    return _without_none_epoch(entry)


def _without_none_epoch(entry):
    """camera_epoch=None builds an entry taught before A13 (no camera_epoch key)."""
    if entry.get("camera_epoch", "") is None:
        entry.pop("camera_epoch")
    return entry


def set_camera_epoch(root, robot_id, epoch=CAMERA_EPOCH, profile="laptop"):
    """The camera pose epoch file of robot_id under root/runs, as camera-home leaves it."""
    from hive_agent.skills import camera_pose
    return camera_pose.restore(root / "runs", profile, robot_id, epoch, "test")


def place_entry(profile="laptop", evidence=None, pose=(1.25, -0.5, 1.5707963267948966), epoch=3, **extra):
    entry = {
        "profile": profile,
        "evidence": evidence or ("emulated" if profile == "laptop" else "observed"),
        "taught_at": "2026-11-21T12:00:00+00:00",
        "sensor": "robot_pose",
        "topic": "/hive/robot_pose",
        "frame_id": "map",
        "pose": {"x": pose[0], "y": pose[1], "yaw": pose[2]},
        "epoch": epoch,
        "map": {"id": "dropoff_zone_20261121T120000Z",
                "path": "runs/teach/laptop/rover_a/dropoff_zone_20261121T120000Z.pgm", "sha256": "c" * 64},
    }
    entry.update(extra)
    return entry


# A pinhole 0.12 m above the floor at (1.9, 2.5) looking +x, 12 degrees down, f 466 px, 640x480 (the emulated
# camera_01's geometry): floor_project is its exact floor -> image map, FLOOR_XY marks it sees.
FLOOR_XY = ((2.6, 2.75), (2.9, 2.3), (3.2, 2.85), (3.5, 2.05), (3.7, 2.6), (3.1, 2.0), (3.8, 2.25))


def floor_project(x, y, cam=(1.9, 2.5), height=0.12, pitch=math.radians(12.0), f=466.0, c=(319.5, 239.5)):
    fwd, left = x - cam[0], y - cam[1]
    zc = fwd * math.cos(pitch) + height * math.sin(pitch)
    yc = -fwd * math.sin(pitch) + height * math.cos(pitch)
    return c[0] + f * (-left) / zc, c[1] + f * yc / zc


def floor_entry(profile="laptop", evidence=None, xy=FLOOR_XY, px=None, noise_px=0.3, **extra):
    """A floor teach entry whose H and RMS are the real fit of its marks (pixel noise noise_px)."""
    from hive_agent.skills import floor
    if px is None:
        px = [(u + noise_px * math.sin(k), v + noise_px * math.cos(k))
              for k, (u, v) in enumerate(floor_project(x, y) for x, y in xy)]
    fit = floor.fit(px, xy)
    entry = {
        "profile": profile,
        "evidence": evidence or ("emulated" if profile == "laptop" else "observed"),
        "taught_at": "2026-11-28T12:00:00+00:00",
        "sensor": "camera",
        "topic": "/camera/raw",
        "image": {"width": 640, "height": 480, "path": "runs/teach/laptop/rover_c/floor_x.png", "sha256": "d" * 64},
        "mode": "blobs",
        "marks": [{"px": [float(u), float(v)], "xy_m": [float(x), float(y)]} for (u, v), (x, y) in zip(px, xy)],
        "h_px_to_m": floor.as_rows(fit.h),
        "rms_px": fit.rms_px,
        "camera_epoch": CAMERA_EPOCH,
    }
    entry.update(extra)
    return _without_none_epoch(entry)


def approach_entry(profile="laptop", evidence=None, stop_row=305, label="red_block", standoff_m=0.30, **extra):
    """An approach stop (A13): no camera_epoch (a mount property)."""
    entry = {
        "profile": profile,
        "evidence": evidence or ("emulated" if profile == "laptop" else "observed"),
        "taught_at": "2026-12-02T12:00:00+00:00",
        "sensor": "camera",
        "topic": "/camera/raw",
        "image": {"width": 640, "height": 480, "path": "runs/teach/laptop/rover_c/approach_x.png", "sha256": "f" * 64},
        "label": label,
        "standoff_m": standoff_m,
        "stop_row": stop_row,
        "center_err_px": 1.5,
    }
    entry.update(extra)
    return entry


def teach(routes=None, areas=None, places=None, floors=None, approaches=None):
    out = {"routes": routes or {}, "areas": areas or {}}
    if places is not None:
        out["places"] = places
    if floors is not None:
        out["floors"] = floors
    if approaches is not None:
        out["approaches"] = approaches
    return out
