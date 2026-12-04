#!/usr/bin/env python3
"""Phase B2 step 5: choose the desktop's open-vocabulary detector by measurement.

    detector_bench.py --capture DIR --out DIR [--candidates backend:weights ...] [--device cuda]

On every frame pair of a perception_capture.py run, each candidate runs two ways:
    A  "box" + colour check   the production query path (pipeline.run_query of "red box": the detector on the noun,
                              then the colour check, policy vision.colour_name_share)
    B  "red box"              the detector alone on the whole phrase (the model's own idea of red)
Latency is the wall time of each call on this machine's GPU after WARMUP calls (A: the whole query with colour check
and depth; B: the detector call).

Nobody labels the frames. The reference (REF) of a frame is the red-box location most runs agree on: boxes that
pass the red colour check (A's passed boxes, B's boxes whose inner part is red), grouped by IoU >= REF_IOU; the group
found by the most runs is REF when at least REF_MIN_SUPPORT of them found it, else the frame has no REF. Per run:
    hits        frames where one of its boxes matches REF (IoU >= REF_IOU)
    false hits  its boxes that match no REF (a decoy, the background, a second box on the same object)
    misses      frames with a REF it did not find
The pick is by hits, then latency (median), on strategy A (the path the node runs). The contact sheet draws every
frame with REF (thick green) and the picked candidate's A boxes (thin yellow, red when false): the person's yes/no
on it is the only labelling (rule 8: they are never asked where anything is).

Writes bench.json, table.md and contact_sheet.png into --out; prints the table and the pick. Exit 0, 1 on no frames.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import perception_params
from hive_agent.perception import color, detector as detectors, pipeline
from hive_agent.perception.depth import Intrinsics
from hive_agent.perception.track import iou
from hive_agent.policy import load_policy, policy_path

CANDIDATES = ("yolo_world:yolov8s-worldv2.pt", "yolo_world:yolov8l-worldv2.pt", "yoloe:yoloe-11s-seg.pt",
              "yoloe:yoloe-11l-seg.pt", "grounding_dino:IDEA-Research/grounding-dino-tiny")
TARGET = "red box"
WARMUP = 3
REF_IOU = 0.5
REF_MIN_SUPPORT = 3
SHEET_COLS = 6


def load_frames(capture):
    frames = []
    for meta_path in sorted(Path(capture).glob("[0-9][0-9][0-9].json")):
        meta = json.loads(meta_path.read_text())
        stem = meta_path.with_suffix("")
        bgr = cv2.imread(f"{stem}.color.png", cv2.IMREAD_COLOR)
        depth = cv2.imread(f"{stem}.depth.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        i = meta["intrinsics"]
        k = Intrinsics(i["width"], i["height"], i["fx"], i["fy"], i["cx"], i["cy"], i["frame_id"])
        frames.append({"name": meta["frame"], "rgb": np.ascontiguousarray(bgr[..., ::-1]), "depth": depth, "k": k})
    return frames


def run_candidate(det, frames, cfg):
    """Per frame {A: passed boxes, A_rejected, B: boxes with colour, lat_A_ms, lat_B_ms}."""
    query = color.parse_query(TARGET)
    f0 = frames[0]
    for _ in range(WARMUP):
        pipeline.run_query(query, f0["rgb"], f0["depth"], f0["k"], det, cfg, "warm")
        det.detect(f0["rgb"], TARGET)
    out = []
    for f in frames:
        t0 = time.perf_counter()
        passed, rejected = pipeline.run_query(query, f["rgb"], f["depth"], f["k"], det, cfg, f["name"])
        lat_a = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        raw = det.detect(f["rgb"], TARGET)
        lat_b = (time.perf_counter() - t0) * 1000
        b = []
        for box in raw:
            c = color.box_colour(f["rgb"], box.bbox, cfg.inner_frac)
            b.append({"bbox": [round(v, 1) for v in box.bbox], "score": box.score,
                      "colour": {"name": c.name, "share": c.share},
                      "red": color.colour_passes(c, "red", cfg.colour_share)})
        out.append({"frame": f["name"], "A": [{k: d[k] for k in ("bbox", "score", "colour", "range_m")} for d in passed],
                    "A_rejected": len(rejected), "B": b, "lat_A_ms": round(lat_a, 2), "lat_B_ms": round(lat_b, 2)})
    return out




def reference(results, n_frames):
    """Per frame the REF box (list) or None (module doc)."""
    refs = []
    for i in range(n_frames):
        votes = []   # (box, run)
        for name, per_frame in results.items():
            fr = per_frame[i]
            votes += [(d["bbox"], f"{name}|A") for d in fr["A"]]
            votes += [(d["bbox"], f"{name}|B") for d in fr["B"] if d["red"]]
        groups = []   # [boxes, runs]
        for box, run in votes:
            for g in groups:
                if iou(box, g[0][0]) >= REF_IOU:
                    g[0].append(box)
                    g[1].add(run)
                    break
            else:
                groups.append([[box], {run}])
        best = max(groups, key=lambda g: len(g[1]), default=None)
        if best is None or len(best[1]) < REF_MIN_SUPPORT:
            refs.append(None)
        else:
            refs.append([round(float(np.median([b[j] for b in best[0]])), 1) for j in range(4)])
    return refs


def score(boxes_per_frame, refs):
    hits = false = misses = 0
    for boxes, ref in zip(boxes_per_frame, refs):
        matched = [b for b in boxes if ref is not None and iou(b, ref) >= REF_IOU]
        if ref is not None and matched:
            hits += 1
        elif ref is not None:
            misses += 1
        false += len(boxes) - min(len(matched), 1)
    return {"hits": hits, "false_hits": false, "misses": misses}


def table(results, refs):
    rows = []
    for name, per_frame in results.items():
        for strat, key, lat in (("A box+colour", "A", "lat_A_ms"), ("B red box", "B", "lat_B_ms")):
            boxes = [[d["bbox"] for d in fr[key]] for fr in per_frame]
            lats = sorted(fr[lat] for fr in per_frame)
            rows.append({"candidate": name, "strategy": strat, **score(boxes, refs),
                         "latency_median_ms": round(statistics.median(lats), 1),
                         "latency_p90_ms": round(lats[min(len(lats) - 1, int(0.9 * len(lats)))], 1)})
    return rows


def pick(rows):
    a = [r for r in rows if r["strategy"].startswith("A")]
    return sorted(a, key=lambda r: (-r["hits"], r["latency_median_ms"]))[0]


def markdown(rows, refs, chosen):
    n_ref = sum(r is not None for r in refs)
    lines = [f"frames {len(refs)}, with a REF {n_ref}", "",
             "| candidate | strategy | hits | false hits | misses | latency median ms | p90 ms |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['candidate']} | {r['strategy']} | {r['hits']} | {r['false_hits']} | {r['misses']} | "
              f"{r['latency_median_ms']} | {r['latency_p90_ms']} |" for r in rows]
    lines += ["", f"pick (hits, then latency, strategy A): {chosen['candidate']}"]
    return "\n".join(lines)


def contact_sheet(frames, refs, chosen_frames, path):
    tiles = []
    for f, ref, fr in zip(frames, refs, chosen_frames):
        img = np.ascontiguousarray(f["rgb"][..., ::-1]).copy()
        if ref is not None:
            x0, y0, x1, y1 = (int(round(v)) for v in ref)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 200, 0), 3)
            cv2.putText(img, "REF", (x0, max(10, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)
        for d in fr["A"]:
            x0, y0, x1, y1 = (int(round(v)) for v in d["bbox"])
            ok = ref is not None and iou(d["bbox"], ref) >= REF_IOU
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 230, 255) if ok else (0, 0, 255), 1)
        cv2.putText(img, f"{f['name']} {'REF' if ref else 'no REF'} {len(fr['A'])} box", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    h, w = tiles[0].shape[:2]
    rows = [tiles[i:i + SHEET_COLS] for i in range(0, len(tiles), SHEET_COLS)]
    rows[-1] += [np.zeros((h, w, 3), np.uint8)] * (SHEET_COLS - len(rows[-1]))
    cv2.imwrite(str(path), np.vstack([np.hstack(r) for r in rows]))


def make(spec, policy, device):
    backend, weights = spec.split(":", 1)
    keys = {"yolo_world": "perception.detect.yolo_world_min_score", "yoloe": "perception.detect.yoloe_min_score",
            "grounding_dino": "perception.detect.grounding_dino_box_score"}
    return detectors.make_detector(backend, "desktop", weights=weights, min_score=policy.value(keys[backend]),
                                   text_score=policy.value("perception.detect.grounding_dino_text_score"),
                                   device=device)


def main(argv=None):
    p = argparse.ArgumentParser(prog="detector_bench.py")
    p.add_argument("--capture", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--candidates", nargs="+", default=list(CANDIDATES))
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    policy = load_policy(policy_path(root))
    cfg = pipeline.Config(**{f: policy.value(k) for f, k in perception_params.POLICY.items()}, width_m=None)
    frames = load_frames(args.capture)
    if not frames:
        print(f"detector_bench.py: no frames in {args.capture}")
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, made = {}, {}
    for spec in args.candidates:
        t0 = time.perf_counter()
        det = make(spec, policy, args.device)
        made[spec] = round(time.perf_counter() - t0, 1)
        results[spec] = run_candidate(det, frames, cfg)
        print(f"[bench] {spec}: loaded {made[spec]} s, {len(frames)} frames", flush=True)
        del det
    refs = reference(results, len(frames))
    rows = table(results, refs)
    chosen = pick(rows)
    text = markdown(rows, refs, chosen)
    contact_sheet(frames, refs, results[chosen["candidate"]], out / "contact_sheet.png")
    (out / "table.md").write_text(text + "\n")
    (out / "bench.json").write_text(json.dumps({"capture": str(args.capture), "frames": len(frames),
                                                "candidates": args.candidates, "load_s": made, "refs": refs,
                                                "rows": rows, "pick": chosen, "results": results,
                                                "ref_iou": REF_IOU, "ref_min_support": REF_MIN_SUPPORT,
                                                "warmup": WARMUP}, indent=1) + "\n")
    print(text)
    print(f"contact sheet: {out / 'contact_sheet.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
