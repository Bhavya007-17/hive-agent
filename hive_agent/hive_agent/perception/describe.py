"""A vision-language model's description of one camera frame: the agent's scene hint (no ROS).

The perception node (hive_car_stack/perception_node.py) describes the colour frame a look used, or the newest one,
with a local open-source vision-language model through Ollama's HTTP API (POST <url>/api/chat, the frame as a
base64 PNG), on the machine that holds the frames: images never cross rosbridge. The words are a hint for the
planner (walls, open floor, objects, whether the query's object seems to be there), never a measurement: numbers
come from depth and the detector, success from the verifier on a fresh frame. Nothing in safety, the verifier or
the fallback reads them.

    vlm = OllamaVlm(model, url, timeout_s=..., max_tokens=..., num_ctx=..., keep_alive_s=...)
    describe_frame(vlm, rgb, frame_stamp, query) -> hive.perception-describe.v1

Every failure (no server, the model not pulled, a timeout, an empty or malformed reply) is the answer's `error`
with `text` None: the look goes on without a scene.
"""
from __future__ import annotations

import base64
import json
import socket
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

SCHEMA_DESCRIBE = "hive.perception-describe.v1"
NOTE = "a vision model's description of one camera frame: a hint, not a measurement"
ERROR_MAX = 200
# The prompt, chosen on the desktop's saved real frames (DECISIONS): it asks for what the planner cannot read from
# the numbers (what an obstacle is, which side looks open, what objects and colours are where) in words of side and
# nearness, never metres; the query is asked about with "no unless clearly seen", so a model that only half-sees
# something does not report the goal's object.
PROMPT = (
    "You see through the forward camera of a small robot that drives on the floor; the camera is low, just above "
    "the floor. Describe the scene so the robot can decide where to drive. In at most 5 short lines, say:\n"
    "- what is in front of the robot and how close it looks (touching, near, far);\n"
    "- which sides (left, centre, right) show open floor, and which are blocked and by what;\n"
    "- each distinct object you can see: its colour and where it is in the image (left, centre, right);\n"
    "{target}"
    "Only describe what is visible. Do not give distances in metres."
)
TARGET = "- whether a {query} is visible: say no unless you clearly see one; if yes, where in the image.\n"


class VlmError(Exception):
    """The vision model gave no description. str() says why in a few words."""


def prompt_for(query: str | None) -> str:
    """The prompt for one frame; with a query, the line asking whether that object is visible."""
    text = (query or "").strip()
    return PROMPT.format(target=TARGET.format(query=text) if text else "")


def png_base64(rgb: np.ndarray) -> str:
    ok, png = cv2.imencode(".png", np.ascontiguousarray(rgb[..., ::-1]))
    if not ok:
        raise VlmError("the frame did not encode as PNG")
    return base64.b64encode(png.tobytes()).decode("ascii")


class OllamaVlm:
    """One vision model served by a local Ollama (POST /api/chat, stream false, temperature 0). Its numbers come from
    arena/policy.yaml (perception.describe.*); opener is urllib.request.urlopen, replaceable in tests."""

    def __init__(self, model: str, url: str, *, timeout_s: float, max_tokens: int, num_ctx: int,
                 keep_alive_s: float, opener=urllib.request.urlopen):
        if not (isinstance(model, str) and model.strip()):
            raise ValueError("the vision model needs a model id")
        self.model, self.url = model, url.rstrip("/")
        self.timeout_s, self.max_tokens, self.num_ctx = float(timeout_s), int(max_tokens), int(num_ctx)
        self.keep_alive_s = float(keep_alive_s)
        self._open = opener

    def request_body(self, image_b64: str, prompt: str) -> dict:
        keep = int(self.keep_alive_s) if self.keep_alive_s < 0 else f"{int(self.keep_alive_s)}s"
        return {"model": self.model, "stream": False, "keep_alive": keep,
                "options": {"temperature": 0, "num_predict": self.max_tokens, "num_ctx": self.num_ctx},
                "messages": [{"role": "user", "content": prompt, "images": [image_b64]}]}

    def describe(self, rgb: np.ndarray, prompt: str, timeout_s: float | None = None) -> str:
        """The model's text for one RGB frame; VlmError with a short reason on any failure."""
        body = json.dumps(self.request_body(png_base64(rgb), prompt)).encode()
        req = urllib.request.Request(f"{self.url}/api/chat", data=body, headers={"Content-Type": "application/json"})
        bound = self.timeout_s if timeout_s is None else float(timeout_s)
        try:
            with self._open(req, timeout=bound) as resp:
                answer = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = json.loads(exc.read() or b"{}").get("error", "")
            except (ValueError, AttributeError, OSError):
                pass
            raise VlmError(f"HTTP {exc.code} from {self.url}: {detail or exc.reason}"[:ERROR_MAX]) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise VlmError(f"no answer within {bound:g} s (policy perception.describe)") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise VlmError(f"no answer within {bound:g} s (policy perception.describe)") from exc
            raise VlmError(f"{self.url} unreachable: {exc.reason}"[:ERROR_MAX]) from exc
        except (OSError, ValueError) as exc:
            raise VlmError(f"{type(exc).__name__}: {exc}"[:ERROR_MAX]) from exc
        text = ((answer.get("message") or {}).get("content") or "").strip() if isinstance(answer, dict) else ""
        if not text:
            raise VlmError("the model answered with no text")
        return text


def describe_frame(vlm, rgb: np.ndarray | None, frame_stamp: float | None, query: str | None = None,
                   *, why_none: str | None = None, clock=time.monotonic) -> dict:
    """hive.perception-describe.v1 of one frame: {schema, model, frame_stamp, query, note, text, error, latency_ms}.
    vlm None (no vision model on this profile) or rgb None (no frame) answers with error and text None; so does any
    VlmError of the model. Never raises for the model's sake."""
    out = {"schema": SCHEMA_DESCRIBE, "model": getattr(vlm, "model", None),
           "frame_stamp": None if frame_stamp is None else round(frame_stamp, 3), "query": query or None,
           "note": NOTE, "text": None, "error": None, "latency_ms": None}
    if vlm is None:
        out["error"] = why_none or "no vision model configured"
        return out
    if rgb is None:
        out["error"] = why_none or "no colour frame yet"
        return out
    t0 = clock()
    try:
        out["text"] = vlm.describe(rgb, prompt_for(query))
    except VlmError as exc:
        out["error"] = str(exc)[:ERROR_MAX]
    except Exception as exc:  # noqa: BLE001 - a look never fails for its hint's sake; the error says what broke
        out["error"] = f"{type(exc).__name__}: {exc}"[:ERROR_MAX]
    out["latency_ms"] = round((clock() - t0) * 1000, 1)
    return out
