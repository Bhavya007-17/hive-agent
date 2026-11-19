"""Builders of arena `perception` and `teach` sections for the hive_agent.teach / skills tests (not a test module).
Robot ids are test ids, never a fleet's."""
import copy

ROBOT = "rover_a"
CAMERA_ROBOT = "rover_c"

PERCEPTION = {
    "freshness": {"periods": 3},
    "scan_route": {"scans": 5, "blocked_votes": 3, "min_points": 3, "margin_m": 0.10},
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
    }
    entry.update(extra)
    return entry


def teach(routes=None, areas=None):
    return {"routes": routes or {}, "areas": areas or {}}
