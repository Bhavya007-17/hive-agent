"""Open-vocabulary detectors behind one interface (B2): `detect(rgb, noun)` -> boxes of that noun phrase.

Backends (the desktop's is chosen by measurement, DECISIONS B2, scripts/detector_bench.py):

    yolo_world      Ultralytics YOLO-World v2 (weights e.g. yolov8l-worldv2.pt), classes set to the noun phrase
    yoloe           Ultralytics YOLOE (weights e.g. yoloe-11l-seg.pt), text prompt = the noun phrase
    grounding_dino  Hugging Face transformers Grounding DINO (model id e.g. IDEA-Research/grounding-dino-tiny)
    emulated_color  laptop only: connected regions of one chromatic colour name (color.py) in the emulator's flat
                    colours, every region at least s_min saturated a candidate of any noun (policy
                    perception.detect.emulated_s_min: the arena's vivid object colours, not the cars' dull bodies);
                    every result is labelled emulated

The heavy libraries (torch, ultralytics, transformers: requirements-perception.txt) are imported only when such a
backend is made. A detector is not thread-safe: the caller serialises detect() calls. Images are RGB uint8.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .color import ACHROMATIC, NAMES, name_pixels

BACKENDS = ("yolo_world", "yoloe", "grounding_dino", "emulated_color")
EMULATED = "emulated_color"
EMULATED_PROFILES = ("laptop",)
MODELS_ENV = "HIVE_PERCEPTION_MODELS"


class DetectorRefused(ValueError):
    """A backend that must not run here (the emulated detector off the laptop, an unknown backend)."""


@dataclass(frozen=True)
class Box:
    bbox: tuple    # (x0, y0, x1, y1) pixels, float
    score: float
    label: str


def models_dir() -> Path:
    """Where model weights live (outside the repo): $HIVE_PERCEPTION_MODELS, else ~/.cache/hive_perception."""
    return Path(os.environ.get(MODELS_ENV) or Path.home() / ".cache" / "hive_perception")


def _weights_path(weights: str) -> str:
    local = models_dir() / weights
    return str(local) if local.exists() else weights


def _in_models_dir():
    """Run a model load in models_dir(): Ultralytics downloads and looks up its assets (the CLIP / MobileCLIP text
    models, `weights_dir` = "weights") relative to the working directory, which would otherwise fill the repo."""
    path = models_dir()
    path.mkdir(parents=True, exist_ok=True)
    return contextlib.chdir(path)


class EmulatedColorDetector:
    """Laptop only: each connected region (8-connected) of one chromatic colour name with at least min_area_px
    pixels, each pixel at least s_min saturated (OpenCV 0..255), is a candidate of the noun; score = its pixel count
    over its box's area. s_min (B4): the emulator paints its objects in the arena's vivid colours (S >= 195) and the
    cars' bodies and the crate dull (S 113-136); a real detector tells a car from a box by its shape, this one cannot
    (the gripper car's dull red body was the only "red box" in view at B4's laptop gate)."""

    backend, emulated = EMULATED, True

    def __init__(self, min_area_px: int, s_min: int = 0):
        if not min_area_px >= 1:
            raise ValueError(f"min_area_px must be >= 1, got {min_area_px!r}")
        if not 0 <= s_min <= 255:
            raise ValueError(f"s_min must be 0..255 (OpenCV saturation), got {s_min!r}")
        self.min_area_px = int(min_area_px)
        self.s_min = int(s_min)
        self.weights = None

    def detect(self, rgb: np.ndarray, noun: str) -> list:
        names = name_pixels(rgb)
        vivid = None
        if self.s_min > 0:
            flat = np.ascontiguousarray(rgb, dtype=np.uint8).reshape(-1, 1, 3)
            vivid = cv2.cvtColor(flat, cv2.COLOR_RGB2HSV)[:, 0, 1].reshape(names.shape) >= self.s_min
        boxes = []
        for index, name in enumerate(NAMES):
            if name in ACHROMATIC:
                continue
            hit = names == index
            mask = (hit if vivid is None else hit & vivid).astype(np.uint8)
            if not mask.any():
                continue
            count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for i in range(1, count):
                x, y, w, h, area = (int(v) for v in stats[i])
                if area >= self.min_area_px:
                    boxes.append(Box((float(x), float(y), float(x + w), float(y + h)), round(area / (w * h), 3), noun))
        return sorted(boxes, key=lambda b: -b.score)


class YoloWorldDetector:
    backend, emulated = "yolo_world", False

    def __init__(self, weights: str, min_score: float, device: str):
        from ultralytics import YOLOWorld
        self.weights, self.min_score, self.device = weights, min_score, device
        with _in_models_dir():
            self._model = YOLOWorld(_weights_path(weights))
        self._noun, self._embeddings = None, {}

    # Switching the noun (B2, measured on the desktop RTX 3060): Ultralytics' set_classes rebuilds the CLIP text model
    # on every call (cache_clip_model=False, about 2 s) and drops the predictor, whose re-setup alone costs 250-330 ms.
    # Here the text model is built once, each noun's embedding is computed once and kept, and the embedding is
    # written into the model and into the predictor's own (fused) copy; leaving that copy alone gives the old
    # noun's boxes. Checked against the stock set_classes on Ultralytics' bus.jpg / zidane.jpg (same boxes, names).
    def _embedding(self, noun):
        if noun not in self._embeddings:
            with _in_models_dir():   # the text model's weights download / load relative to the working directory
                self._embeddings[noun] = self._model.model.get_text_pe([noun], cache_clip_model=True)
        return self._embeddings[noun]

    @staticmethod
    def _set(module, noun, embedding):
        module.txt_feats = embedding
        module.model[-1].nc = 1
        module.names = [noun]

    def _classes(self, noun):
        if noun == self._noun:
            return
        embedding = self._embedding(noun)
        predictor = self._model.predictor
        for module in [self._model.model] + ([predictor.model.model] if predictor is not None else []):
            self._set(module, noun, embedding)
        if predictor is not None:
            predictor.model.names = [noun]
        self._noun = noun

    def detect(self, rgb, noun):
        self._classes(noun)
        bgr = np.ascontiguousarray(rgb[..., ::-1])  # Ultralytics reads a numpy image as BGR
        result = self._model.predict(bgr, conf=self.min_score, verbose=False, device=self.device)[0]
        return _ultralytics_boxes(result, noun)


class YoloeDetector(YoloWorldDetector):
    backend = "yoloe"

    def __init__(self, weights: str, min_score: float, device: str):
        from ultralytics import YOLOE
        self.weights, self.min_score, self.device = weights, min_score, device
        with _in_models_dir():
            self._model = YOLOE(_weights_path(weights))
        self._noun, self._embeddings = None, {}

    @staticmethod
    def _set(module, noun, embedding):
        module.set_classes([noun], embedding)   # YOLOEModel.set_classes: names, nc and the prompt embedding


def _ultralytics_boxes(result, noun):
    if result.boxes is None or len(result.boxes) == 0:
        return []
    xyxy = result.boxes.xyxy.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    return sorted((Box(tuple(round(float(v), 1) for v in box), round(float(c), 4), noun)
                   for box, c in zip(xyxy, conf)), key=lambda b: -b.score)


class GroundingDinoDetector:
    backend, emulated = "grounding_dino", False

    def __init__(self, weights: str, min_score: float, text_score: float, device: str):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.weights, self.min_score, self.text_score, self.device = weights, min_score, text_score, device
        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(weights)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(weights).to(device).eval()

    def detect(self, rgb, noun):
        from PIL import Image
        inputs = self._processor(images=Image.fromarray(rgb), text=f"{noun}.", return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            outputs = self._model(**inputs)
        result = self._processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=self.min_score, text_threshold=self.text_score,
            target_sizes=[rgb.shape[:2]])[0]
        boxes = result["boxes"].cpu().numpy()
        scores = result["scores"].cpu().numpy()
        return sorted((Box(tuple(round(float(v), 1) for v in box), round(float(s), 4), noun)
                       for box, s in zip(boxes, scores)), key=lambda b: -b.score)


def make_detector(backend: str, profile: str, *, weights: str | None = None, min_score: float | None = None,
                  text_score: float | None = None, min_area_px: int | None = None, s_min: int | None = None,
                  device: str = "cuda"):
    """The detector of `backend` on `profile`. DetectorRefused: an unknown backend, or emulated_color off the
    laptop (the desktop never runs the emulated detector). Other errors (a missing library, no weights) propagate."""
    if backend not in BACKENDS:
        raise DetectorRefused(f"unknown detector backend {backend!r} (one of {', '.join(BACKENDS)})")
    if backend == EMULATED:
        if profile not in EMULATED_PROFILES:
            raise DetectorRefused(f"the {EMULATED} detector runs only on the laptop profile (emulator colours), "
                                  f"not on {profile!r}")
        return EmulatedColorDetector(min_area_px, 0 if s_min is None else s_min)
    if weights is None or min_score is None:
        raise ValueError(f"backend {backend} needs weights and min_score")
    if backend == "yolo_world":
        return YoloWorldDetector(weights, min_score, device)
    if backend == "yoloe":
        return YoloeDetector(weights, min_score, device)
    if text_score is None:
        raise ValueError("grounding_dino needs text_score")
    return GroundingDinoDetector(weights, min_score, text_score, device)
