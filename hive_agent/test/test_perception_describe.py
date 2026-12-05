"""The scene describer (hive_agent/hive_agent/perception/describe.py) and the perception core's describe: a vision
model's words about one colour frame, a hint for the planner. Fake models and a fake HTTP opener only: no network.

Degradation first: no model, no frame, the server unreachable, the model not pulled, a timeout and an empty reply
each answer text None with a short error, before a fake model's words come back with the frame they describe."""
import base64
import io
import json
import socket
import threading
import urllib.error

import cv2
import numpy as np
import pytest

from hive_agent.perception import describe
from test_perception_core import fed_core


class FakeVlm:
    """A vision model that answers words, or raises; records each frame and prompt it was given."""

    def __init__(self, text="ahead: a white wall, near. left: open floor.", error=None, model="fake-vl:1b",
                 gate=None):
        self.text, self.error, self.model, self.gate = text, error, model, gate
        self.calls = []

    def describe(self, rgb, prompt, timeout_s=None):
        self.calls.append((rgb.copy(), prompt, timeout_s))
        if self.gate is not None:
            assert self.gate.wait(5.0)
        if self.error is not None:
            raise self.error
        return self.text


class Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def opener_answering(payload=None, error=None, seen=None):
    def opener(req, timeout):
        if seen is not None:
            seen.append((req, timeout))
        if error is not None:
            raise error
        return Reply(json.dumps(payload).encode())
    return opener


def vlm(opener, **over):
    kw = {"timeout_s": 6, "max_tokens": 160, "num_ctx": 2048, "keep_alive_s": -1, **over}
    return describe.OllamaVlm("qwen3-vl:4b-instruct", "http://127.0.0.1:11434/", opener=opener, **kw)


FRAME = np.zeros((24, 40, 3), np.uint8)
FRAME[:, :20] = (200, 30, 30)                      # red left half, black right half (RGB)


# ------------------------------------------------------------------ degradation: text None, the error says why


def test_no_model_and_no_frame_answer_without_text():
    none = describe.describe_frame(None, FRAME, 12.3456, "red box", why_none="no vision model on this profile")
    assert none["text"] is None and none["error"] == "no vision model on this profile" and none["model"] is None
    blank = describe.describe_frame(FakeVlm(), None, None, "red box", why_none="no colour + depth pair yet")
    assert blank["text"] is None and blank["error"] == "no colour + depth pair yet"
    assert blank["model"] == "fake-vl:1b"


@pytest.mark.parametrize("error, expect", [
    (urllib.error.URLError(ConnectionRefusedError(111, "Connection refused")), "unreachable"),
    (urllib.error.HTTPError("http://x/api/chat", 404, "Not Found", {},
                            io.BytesIO(b'{"error": "model \'qwen3-vl:4b-instruct\' not found"}')), "HTTP 404"),
    (socket.timeout("timed out"), "no answer within 6 s"),
    (urllib.error.URLError(socket.timeout("timed out")), "no answer within 6 s"),
])
def test_an_unreachable_missing_or_slow_model_is_an_error_not_a_scene(error, expect):
    out = describe.describe_frame(vlm(opener_answering(error=error)), FRAME, 1.0, "red box")
    assert out["text"] is None and expect in out["error"] and out["latency_ms"] is not None
    if "404" in expect:
        assert "not found" in out["error"]               # Ollama's own words name the missing model


def test_an_empty_or_malformed_reply_is_an_error():
    empty = describe.describe_frame(vlm(opener_answering({"message": {"content": "  "}})), FRAME, 1.0)
    assert empty["text"] is None and "no text" in empty["error"]
    odd = describe.describe_frame(vlm(opener_answering(["not", "a", "chat", "answer"])), FRAME, 1.0)
    assert odd["text"] is None and odd["error"]


def test_a_closed_local_port_degrades_within_the_bound():
    """No Ollama listening: refused at once (Linux) or dropped until the bound (WSL); either way no scene."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    out = describe.describe_frame(describe.OllamaVlm("m", f"http://127.0.0.1:{port}", timeout_s=0.5, max_tokens=8,
                                                     num_ctx=256, keep_alive_s=-1), FRAME, 1.0)
    assert out["text"] is None and out["error"] and out["latency_ms"] < 5000


def test_a_model_that_breaks_otherwise_never_breaks_the_look():
    out = describe.describe_frame(FakeVlm(error=KeyError("message")), FRAME, 1.0)
    assert out["text"] is None and out["error"].startswith("KeyError")


# ------------------------------------------------------------------ the request and the words


def test_the_request_is_one_chat_turn_with_the_frame_as_png_and_the_policy_bounds():
    seen = []
    model = vlm(opener_answering({"message": {"content": "ahead: open floor, far."}}, seen=seen))
    out = describe.describe_frame(model, FRAME, 12.3456, "red box")
    assert out["text"] == "ahead: open floor, far." and out["error"] is None and out["frame_stamp"] == 12.346
    assert out["schema"] == describe.SCHEMA_DESCRIBE and "not a measurement" in out["note"]
    req, timeout = seen[0]
    assert req.full_url == "http://127.0.0.1:11434/api/chat" and timeout == 6.0
    body = json.loads(req.data)
    assert body["model"] == "qwen3-vl:4b-instruct" and body["stream"] is False and body["keep_alive"] == -1
    assert body["options"] == {"temperature": 0, "num_predict": 160, "num_ctx": 2048}
    (msg,) = body["messages"]
    png = cv2.imdecode(np.frombuffer(base64.b64decode(msg["images"][0]), np.uint8), cv2.IMREAD_COLOR)
    assert (png[..., ::-1] == FRAME).all()               # the frame itself, colours kept (RGB in, PNG of BGR)
    assert "red box" in msg["content"] and "no unless you clearly see one" in msg["content"]
    assert vlm(opener_answering({}), keep_alive_s=600).request_body("x", "p")["keep_alive"] == "600s"


def test_the_prompt_asks_for_sides_and_nearness_never_metres_and_the_query_only_when_given():
    with_query, without = describe.prompt_for("red toy car"), describe.prompt_for(None)
    assert "whether a red toy car is visible" in with_query and "visible:" not in without
    for words in ("left, centre, right", "touching, near, far", "colour", "Do not give distances in metres"):
        assert words in with_query and words in without


# ------------------------------------------------------------------ the core: which frame, never holding the frames


def test_the_core_describes_the_frame_a_detect_answer_used_and_saves_the_answer(tmp_path):
    c, clock, k, rgb, d = fed_core(tmp_path)
    fake = FakeVlm()
    c.vlm = fake
    det = c.detect("red block")
    mm = np.rint(d * 1000).astype(np.uint16)
    newer = rgb.copy()
    newer[:10] = 255                                     # a newer frame arrives after the detect
    c.on_depth(1000.0, mm)
    assert c.on_color(1000.0, newer)
    out = c.describe("red block", det["id_prefix"])
    assert out["text"] == fake.text and out["frame_stamp"] == det["frame_stamp"] == 999.4
    assert (fake.calls[0][0] == rgb).all() and "red block" in fake.calls[0][1]
    assert out["id_prefix"] == det["id_prefix"] and out["robot_id"] == "cam" and out["model"] == "fake-vl:1b"
    newest = c.describe(None, None)
    assert newest["frame_stamp"] == 1000.0 and (fake.calls[1][0] == newer).all()
    assert "visible:" not in fake.calls[1][1]
    saved = sorted((tmp_path / "runs").glob("*.scene.json"))
    assert [json.loads(p.read_text())["frame_stamp"] for p in saved] == [999.4, 1000.0]
    with pytest.raises(KeyError, match="no detect answer 'd99'"):
        c.describe(None, "d99")
    with pytest.raises(ValueError, match="query must be a string"):
        c.describe(["red"], None)


def test_without_a_model_the_core_answers_why_and_its_state_names_no_scene_model(tmp_path):
    c, *_ = fed_core(tmp_path)
    out = c.describe("red block", None)
    assert out["text"] is None and "no vision model" in out["error"] and c.state()["scene_model"] is None
    assert c.warm_scene_model(1.0) == (False, "no vision model")
    c.vlm = FakeVlm(model="qwen3-vl:4b-instruct")
    assert c.state()["scene_model"] == "qwen3-vl:4b-instruct"
    assert c.warm_scene_model(60.0) == (True, None) and c.vlm.calls[0][2] == 60.0


def test_a_failing_model_leaves_detect_and_the_state_working(tmp_path):
    c, *_ = fed_core(tmp_path)
    c.vlm = FakeVlm(error=describe.VlmError("no answer within 6 s (policy perception.describe)"))
    out = c.describe("red block", None)
    assert out["text"] is None and "no answer within 6 s" in out["error"]
    assert c.warm_scene_model(60.0)[0] is False
    assert c.detect("red block")["detections"] and c.state()["error"] is None


def test_frames_keep_arriving_while_the_model_answers(tmp_path):
    """The model's second runs outside the frame lock: colour and depth frames pair meanwhile (the relay and the
    odometry behind them never wait for a description)."""
    c, clock, k, rgb, d = fed_core(tmp_path)
    gate = threading.Event()
    c.vlm = FakeVlm(gate=gate)
    answer = {}
    worker = threading.Thread(target=lambda: answer.update(c.describe(None, None)))
    worker.start()
    try:
        mm = np.rint(d * 1000).astype(np.uint16)
        done = threading.Event()

        def feed():
            c.on_depth(1001.0, mm)
            c.on_color(1001.0, rgb)
            c.state()
            done.set()
        threading.Thread(target=feed, daemon=True).start()
        assert done.wait(2.0), "a frame waited for the vision model"
        assert c.newest_pair()[0][0] == 1001.0
    finally:
        gate.set()
        worker.join(5.0)
    assert answer["text"] and answer["frame_stamp"] == 999.4
